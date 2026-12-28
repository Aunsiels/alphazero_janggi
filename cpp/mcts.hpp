// Batched PUCT search. Trees never call the network: they emit leaves into a batch and are resumed
// with the priors and values, so thousands of trees can share one GPU batch.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "position.hpp"

namespace janggi {

struct Config {
    int full_sims = 600, fast_sims = 100;  // playout cap randomization (KataGo); see full_prob
    float full_prob = 0.25f;               // only full searches are noisy and recorded for training
    int leaves = 4;                        // leaves per tree and batch (virtual loss)
    float c_puct = 1.25f, c_puct_base = 19652.f;
    float fpu_reduction = 0.25f;
    float dirichlet_total = 10.f;  // alpha = dirichlet_total / number of legal moves
    float dirichlet_eps = 0.25f;
    int temperature_plies = 30;  // sample moves proportionally to visits before this ply, then argmax
    int max_ply = 200;
    // Resign when the value stays below -resign; 1 disables. Off by default: young networks are
    // overconfident (up to 20% of wrong resignations), which corrupts the training targets.
    float resign = 1.f;
    float resign_disabled = 0.1f;  // share of games played to the end, to measure false resignations
};

using Rng = std::mt19937_64;

// Views on the batch buffers. Rows have MAX_MOVES columns for moves / priors.
struct Batch {
    uint8_t* boards = nullptr;
    float* scalars = nullptr;
    int16_t* moves = nullptr;  // policy indices of the legal moves
    int16_t* counts = nullptr;
    int capacity = 0;
    std::atomic<int> size{0};
};
struct Results {
    const float* priors = nullptr;  // same layout as Batch::moves
    const float* values = nullptr;  // from the point of view of the side to move
};

class Tree {
    struct Edge {
        Move move;
        float prior;
        int n;
        float w;  // total value for the player making the move
        int child;
    };
    enum State : uint8_t { PENDING, EXPANDED, TERMINAL };
    struct Node {
        int first;
        uint16_t count;
        State state;
        int visits;       // sum of the visits of the edges
        float w;          // total value of the edges
        float value;      // network or terminal value, for the side to move
        float explored;   // prior mass of the visited edges
    };
    struct Leaf {
        int node, row, first_step, steps;
        MoveList moves;
    };
    std::vector<Node> nodes, nodes2;
    std::vector<Edge> edges, edges2;
    std::vector<Leaf> pending;
    std::vector<std::pair<int, int>> steps;  // (node, edge) paths of the pending leaves
    bool noisy = false;
    static constexpr float VIRTUAL_LOSS = 1.f;

    void backup(int first, int n, float v) {
        for (int i = first + n - 1; i >= first; --i) {
            v = -v;
            edges[steps[i].second].w += VIRTUAL_LOSS + v;
            nodes[steps[i].first].w += VIRTUAL_LOSS + v;
        }
    }
    void undo(int first, int n) {
        for (int i = first; i < first + n; ++i) {
            Edge& e = edges[steps[i].second];
            Node& p = nodes[steps[i].first];
            e.w += VIRTUAL_LOSS, p.w += VIRTUAL_LOSS, --p.visits;
            if (--e.n == 0) p.explored -= e.prior;
        }
    }

    int select(int id, const Config& c) const {
        const Node& nd = nodes[id];
        const float cpuct = (c.c_puct + std::log((nd.visits + c.c_puct_base + 1) / c.c_puct_base)) *
                            std::sqrt(float(std::max(nd.visits, 1)));
        const bool root = id == 0;
        const float q0 = (nd.value + nd.w) / (1 + nd.visits);
        const float fpu = q0 - (root && noisy ? 0.f : c.fpu_reduction * std::sqrt(std::max(0.f, nd.explored)));
        float best = -1e30f;
        int arg = nd.first;
        for (int i = nd.first; i < nd.first + nd.count; ++i) {
            const Edge& e = edges[i];
            float u = (e.n ? e.w / e.n : fpu) + cpuct * e.prior / (1 + e.n);
            if (u > best) best = u, arg = i;
            // Edges are sorted by prior: the following unvisited ones cannot be better, and below the
            // root (where noise does not reorder priors) visited edges come first.
            if (!e.n && !root) break;
        }
        return arg;
    }

    int copy_subtree(int old_root) {
        nodes2.clear(), edges2.clear();
        nodes2.push_back(nodes[old_root]);
        for (size_t i = 0; i < nodes2.size(); ++i) {
            int first = nodes2[i].first, cnt = nodes2[i].count;
            nodes2[i].first = int(edges2.size());
            for (int k = first; k < first + cnt; ++k) {
                Edge e = edges[k];
                if (e.child >= 0) {
                    nodes2.push_back(nodes[e.child]);
                    e.child = int(nodes2.size()) - 1;
                }
                edges2.push_back(e);
            }
        }
        nodes.swap(nodes2), edges.swap(edges2);
        return 0;
    }

public:
    enum Outcome { LEAF, DONE, COLLISION };

    void reset() { nodes.clear(), edges.clear(), pending.clear(), steps.clear(), noisy = false; }
    bool has_pending() const { return !pending.empty(); }
    bool expanded() const { return !nodes.empty() && nodes[0].state == EXPANDED; }
    int visits() const { return nodes.empty() ? 0 : nodes[0].visits; }
    int root_moves() const { return expanded() ? nodes[0].count : 0; }
    float network_value() const { return nodes[0].value; }
    float root_value() const { return nodes[0].visits ? nodes[0].w / nodes[0].visits : nodes[0].value; }
    template <class F> void for_root(F f) const {  // f(move, visits, prior, q)
        if (expanded())
            for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; ++i) {
                const Edge& e = edges[i];
                f(e.move, e.n, e.prior, e.n ? e.w / e.n : 0.f);
            }
    }

    // One simulation from `root`. On LEAF, a row was added to the batch and the tree waits for it.
    Outcome simulate(const Position& root, Position& p, const Config& c, Batch& b) {
        p = root;
        const int first = int(steps.size());
        int id = 0;
        if (nodes.empty()) {
            nodes.push_back({0, 0, PENDING, 0, 0, 0, 0});
        } else {
            while (true) {
                Node& nd = nodes[id];
                const int n = int(steps.size()) - first;
                if (nd.state == PENDING) {
                    undo(first, n);
                    steps.resize(first);
                    return COLLISION;
                }
                if (nd.state == TERMINAL) {
                    backup(first, n, nd.value);
                    steps.resize(first);
                    return DONE;
                }
                const int ei = select(id, c);
                Edge& e = edges[ei];
                if (e.n++ == 0) nd.explored += e.prior;
                e.w -= VIRTUAL_LOSS, nd.w -= VIRTUAL_LOSS, ++nd.visits;
                steps.push_back({id, ei});
                p.do_move(e.move);
                if (e.child < 0) {
                    id = e.child = int(nodes.size());
                    nodes.push_back({0, 0, PENDING, 0, 0, 0, 0});
                    break;
                }
                id = e.child;
            }
        }
        const int n = int(steps.size()) - first;
        pending.emplace_back();
        Leaf& leaf = pending.back();
        const int winner = id ? p.adjudicate(c.max_ply) : -1;
        if (winner < 0) p.legal_moves(leaf.moves);
        if (winner >= 0 || !leaf.moves.n) {
            nodes[id].state = TERMINAL;
            nodes[id].value = winner == p.stm ? 1.f : -1.f;  // no legal move: checkmated
            pending.pop_back();
            backup(first, n, nodes[id].value);
            steps.resize(first);
            return DONE;
        }
        leaf.node = id, leaf.first_step = first, leaf.steps = n;
        const int row = leaf.row = b.size.fetch_add(1);
        p.encode(b.boards + size_t(row) * SQUARES, b.scalars + size_t(row) * N_SCALARS, c.max_ply);
        int16_t* m = b.moves + size_t(row) * MAX_MOVES;
        for (int i = 0; i < leaf.moves.n; ++i) m[i] = int16_t(policy_index(p.stm, leaf.moves.m[i]));
        b.counts[row] = int16_t(leaf.moves.n);
        return LEAF;
    }

    void receive(const Results& r) {
        for (Leaf& l : pending) {
            Node& nd = nodes[l.node];
            const float* prior = r.priors + size_t(l.row) * MAX_MOVES;
            nd.first = int(edges.size()), nd.count = uint16_t(l.moves.n), nd.state = EXPANDED;
            nd.value = r.values[l.row];
            for (int i = 0; i < l.moves.n; ++i) edges.push_back({l.moves.m[i], prior[i], 0, 0.f, -1});
            std::sort(edges.begin() + nd.first, edges.end(),
                      [](const Edge& a, const Edge& b) { return a.prior > b.prior; });
            backup(l.first_step, l.steps, nd.value);
        }
        pending.clear(), steps.clear();
    }

    void add_noise(const Config& c, Rng& rng) {
        if (noisy || !expanded()) return;
        noisy = true;
        const Node& r = nodes[0];
        std::gamma_distribution<float> gamma(c.dirichlet_total / r.count, 1.f);
        std::vector<float> g(r.count);
        float sum = 1e-20f;
        for (float& x : g) sum += x = gamma(rng);
        for (int i = 0; i < r.count; ++i) {
            float& p = edges[r.first + i].prior;
            p = (1 - c.dirichlet_eps) * p + c.dirichlet_eps * g[i] / sum;
        }
    }

    Move choose(float temperature, Rng& rng) const {
        const Node& r = nodes[0];
        double total = 0;
        int best = r.first;
        for (int i = r.first; i < r.first + r.count; ++i) {
            if (edges[i].n > edges[best].n) best = i;
            if (temperature > 0) total += std::pow(double(edges[i].n), 1.0 / temperature);
        }
        if (temperature > 0 && total > 0) {
            double x = std::uniform_real_distribution<double>(0, total)(rng);
            for (int i = r.first; i < r.first + r.count; ++i)
                if (edges[i].n && (x -= std::pow(double(edges[i].n), 1.0 / temperature)) <= 0) return edges[i].move;
        }
        return edges[best].move;
    }

    // Make the child reached by `m` the new root, keeping its statistics. No leaf may be pending.
    void advance(Move m) {
        int child = -1;
        if (expanded())
            for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; ++i)
                if (edges[i].move == m) child = edges[i].child;
        if (child < 0 || nodes[child].state != EXPANDED) return reset();
        copy_subtree(child);
        noisy = false;
        // Undone virtual visits can leave rounding residue; recompute.
        nodes[0].explored = 0;
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; ++i)
            if (edges[i].n) nodes[0].explored += edges[i].prior;
    }
};

class ThreadPool {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable start, done;
    std::function<void(int, int)> fn;
    std::atomic<int> next{0};
    int total = 0, running = 0;
    uint64_t epoch = 0;
    bool stop = false;

    void work(int tid) {
        constexpr int CHUNK = 4;
        for (int i; (i = next.fetch_add(CHUNK)) < total;)
            for (int k = i; k < std::min(total, i + CHUNK); ++k) fn(k, tid);
    }

public:
    explicit ThreadPool(int n) {
        for (int t = 1; t < n; ++t)
            threads.emplace_back([this, t] {
                uint64_t seen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> l(mu);
                        start.wait(l, [&] { return stop || epoch != seen; });
                        if (stop) return;
                        seen = epoch;
                    }
                    work(t);
                    std::lock_guard<std::mutex> l(mu);
                    if (--running == 0) done.notify_one();
                }
            });
    }
    ~ThreadPool() {
        { std::lock_guard<std::mutex> l(mu); stop = true; }
        start.notify_all();
        for (auto& t : threads) t.join();
    }
    int size() const { return int(threads.size()) + 1; }
    void run(int n, std::function<void(int, int)> f) {
        {
            std::lock_guard<std::mutex> l(mu);
            fn = std::move(f), total = n, next = 0, running = int(threads.size()), ++epoch;
        }
        start.notify_all();
        work(0);
        std::unique_lock<std::mutex> l(mu);
        done.wait(l, [&] { return running == 0; });
    }
};

struct Samples {  // finished training positions, policies in CSR form
    std::vector<uint8_t> boards;
    std::vector<float> scalars, q;
    std::vector<int8_t> z;
    std::vector<int32_t> policy_len;
    std::vector<uint16_t> policy_index, policy_visits;
};
struct GameRecord {
    std::string fen;
    std::vector<Move> moves;
    int winner, plies;
    bool resigned, false_resign, net0_is_blue;
};
struct Stats { uint64_t rows = 0, sims = 0, moves = 0, games = 0; };

// Many concurrent games. In self-play both sides share a tree and games restart forever; in match
// mode each side has its own tree (and network), and every game is played once.
class GamePool {
    struct Game {
        Position pos;
        Tree tree[2];
        Rng rng;
        std::string fen;
        std::vector<Move> moves;
        Samples samples;
        std::vector<uint8_t> sample_color;
        bool full = true, may_resign = true, over = false;
        int bad_streak[2] = {0, 0};
        int would_resign = -1;  // side that would have resigned first
        uint8_t blue_net = 0;
        uint64_t sims = 0, n_moves = 0;
    };
    Config cfg;
    bool match;
    int groups;
    std::vector<Game> games;
    ThreadPool pool;
    std::vector<Position> scratch;
    std::mutex mu;
    Samples ready;
    std::vector<GameRecord> records;
    uint64_t rows = 0, finished = 0;
    Rng setup_rng;

    // The network (match mode) that must search the current position.
    int net_to_move(const Game& g) const { return match ? (g.pos.stm == BLUE ? g.blue_net : 1 - g.blue_net) : 0; }

    void new_game(Game& g, int blue_setup, int red_setup) {
        g.pos = Position::initial(blue_setup, red_setup);
        g.fen = g.pos.to_fen();
        g.moves.clear(), g.samples = Samples(), g.sample_color.clear();
        g.tree[0].reset(), g.tree[1].reset();
        g.bad_streak[0] = g.bad_streak[1] = 0, g.would_resign = -1;
        std::uniform_real_distribution<float> u(0, 1);
        g.may_resign = cfg.resign < 1 && u(g.rng) >= cfg.resign_disabled;
        g.full = match || u(g.rng) < cfg.full_prob;
    }

    void record(Game& g, const Tree& t) {
        Samples& s = g.samples;
        s.boards.resize(s.boards.size() + SQUARES), s.scalars.resize(s.scalars.size() + N_SCALARS);
        g.pos.encode(&s.boards[s.boards.size() - SQUARES], &s.scalars[s.scalars.size() - N_SCALARS], cfg.max_ply);
        int n = 0;
        t.for_root([&](Move m, int visits, float, float) {
            if (!visits) return;
            s.policy_index.push_back(uint16_t(policy_index(g.pos.stm, m)));
            s.policy_visits.push_back(uint16_t(std::min(visits, 65535)));
            ++n;
        });
        s.policy_len.push_back(n);
        s.q.push_back(t.root_value());
        g.sample_color.push_back(uint8_t(g.pos.stm));
    }

    template <class V> static void append(V& a, const V& b) { a.insert(a.end(), b.begin(), b.end()); }

    void finish(Game& g, int winner, bool resigned) {
        for (uint8_t c : g.sample_color) g.samples.z.push_back(c == winner ? 1 : -1);
        GameRecord r{g.fen, g.moves, winner, g.pos.ply, resigned,
                     g.would_resign >= 0 && g.would_resign == winner, g.blue_net == 0};
        std::lock_guard<std::mutex> l(mu);
        append(ready.boards, g.samples.boards), append(ready.scalars, g.samples.scalars);
        append(ready.q, g.samples.q), append(ready.z, g.samples.z);
        append(ready.policy_len, g.samples.policy_len);
        append(ready.policy_index, g.samples.policy_index);
        append(ready.policy_visits, g.samples.policy_visits);
        records.push_back(std::move(r));
        ++finished;
    }

    // Returns true if the game ended.
    bool play(Game& g, Move m) {
        g.pos.do_move(m);
        g.moves.push_back(m);
        ++g.n_moves;
        g.tree[0].advance(m);
        if (match) g.tree[1].advance(m);
        else g.full = std::uniform_real_distribution<float>(0, 1)(g.rng) < cfg.full_prob;
        int w = g.pos.adjudicate(cfg.max_ply);
        if (w < 0) {
            MoveList l;
            g.pos.legal_moves(l);
            if (!l.n) w = g.pos.stm ^ 1;
        }
        if (w < 0) return false;
        finish(g, w, false);
        return true;
    }

    // Play the searched move; returns true if the game ended.
    bool decide(Game& g, Tree& t) {
        const int us = g.pos.stm;
        if (!match && g.full && t.root_moves() > 1) record(g, t);
        g.bad_streak[us] = t.root_value() < -cfg.resign ? g.bad_streak[us] + 1 : 0;
        if (cfg.resign < 1 && g.bad_streak[us] >= 2 && g.would_resign < 0) {
            g.would_resign = us;
            if (g.may_resign) {
                g.would_resign = -1;
                finish(g, us ^ 1, true);
                return true;
            }
        }
        return play(g, t.choose(g.pos.ply < cfg.temperature_plies ? 1.f : 0.f, g.rng));
    }

    void advance(Game& g, int net, Position& p, Batch& b) {
        int leaves = 0;
        while (!g.over && net_to_move(g) == net) {
            Tree& t = g.tree[net];
            if (!t.has_pending()) {
                bool ended = false, moved = false;
                if (t.expanded()) {
                    if (g.full && !match) t.add_noise(cfg, g.rng);
                    if (t.root_moves() == 1 || t.visits() >= (g.full ? cfg.full_sims : cfg.fast_sims))
                        ended = decide(g, t), moved = true;
                }
                if (ended) {
                    if (match) g.over = true;
                    else {
                        std::uniform_int_distribution<int> four(0, 3);
                        int a = four(g.rng), c = four(g.rng);
                        new_game(g, a, c);
                    }
                }
                if (moved) continue;
            } else if (leaves >= cfg.leaves || !t.expanded() ||
                       t.visits() >= (g.full ? cfg.full_sims : cfg.fast_sims)) {
                return;
            }
            auto o = t.simulate(g.pos, p, cfg, b);
            ++g.sims;
            if (o == Tree::LEAF) ++leaves;
            if (o == Tree::COLLISION) { --g.sims; return; }
        }
    }

public:
    GamePool(Config c, int n_games, int n_groups, int n_threads, bool match_mode, uint64_t seed)
        : cfg(c), match(match_mode), groups(match_mode ? 2 : n_groups), games(n_games), pool(n_threads),
          scratch(pool.size()), setup_rng(seed) {
        if (n_games < 1 || groups < 1 || c.leaves < 1 || c.full_sims < 2 || c.fast_sims < 2 ||
            c.max_ply < 1 || c.max_ply > MAX_HISTORY / 2)
            throw std::invalid_argument("invalid pool configuration");
        std::uniform_int_distribution<int> four(0, 3);
        int a = 0, b = 0;
        for (int i = 0; i < n_games; ++i) {
            games[i].rng.seed(setup_rng());
            if (!match || i % 2 == 0) a = four(setup_rng), b = four(setup_rng);
            games[i].blue_net = match ? i % 2 : 0;  // both networks play both sides of each setup
            new_game(games[i], a, b);
        }
    }

    int capacity() const {
        return (match ? int(games.size()) : (int(games.size()) + groups - 1) / groups) * cfg.leaves;
    }

    // Feed the results of the previous batch of this group (ignored the first time), then search until
    // every game of the group waits for the network. Returns the number of rows to evaluate.
    int step(int group, const Results& r, Batch& b) {
        b.size = 0;
        const int n = match ? int(games.size()) : (int(games.size()) - group + groups - 1) / groups;
        pool.run(n, [&](int i, int tid) {
            Game& g = games[match ? i : i * groups + group];
            const int net = match ? group : 0;
            if (g.over || net_to_move(g) != net) return;
            if (g.tree[net].has_pending()) g.tree[net].receive(r);
            advance(g, net, scratch[tid], b);
        });
        rows += b.size;
        return b.size;
    }

    bool all_over() const {
        for (const Game& g : games) if (!g.over) return false;
        return true;
    }
    Stats stats() const {
        Stats s;
        s.rows = rows, s.games = finished;
        for (const Game& g : games) s.sims += g.sims, s.moves += g.n_moves;
        return s;
    }
    std::pair<Samples, std::vector<GameRecord>> drain() {
        std::pair<Samples, std::vector<GameRecord>> out;
        std::swap(out.first, ready), std::swap(out.second, records);
        return out;
    }
};

}  // namespace janggi
