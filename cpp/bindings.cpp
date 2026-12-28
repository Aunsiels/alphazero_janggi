#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mcts.hpp"

namespace py = pybind11;
using namespace janggi;

template <class T> using In = py::array_t<T, py::array::c_style>;

static std::string square(int s) { return std::string(1, char('a' + s % 9)) + std::to_string(s / 9 + 1); }

static std::string to_uci(Move m) { return m == PASS ? "pass" : square(move_from(m)) + square(move_to(m)); }

static Move from_uci(const std::string& u) {
    if (u == "pass") return PASS;
    size_t i = 0;
    auto sq = [&] {
        int f = i < u.size() ? u[i++] - 'a' : -1, r = 0;
        while (i < u.size() && u[i] >= '0' && u[i] <= '9' && r < 100) r = r * 10 + u[i++] - '0';
        if (!Tables::in(r - 1, f)) throw py::value_error("bad move: " + u);
        return (r - 1) * 9 + f;
    };
    int a = sq(), b = sq();
    if (i != u.size()) throw py::value_error("bad move: " + u);
    return a == b ? PASS : make_move(a, b);  // UCI writes a pass as a null move
}

static std::vector<Move> legal(const Position& p) {
    MoveList l;
    p.legal_moves(l);
    return {l.m, l.m + l.n};
}

// Raw views on NumPy arrays; the shapes are checked because the C++ side writes without bounds.
struct Buffers {
    Batch batch;
    Results results;
    Buffers(In<uint8_t>& boards, In<float>& scalars, In<int16_t>& moves, In<int16_t>& counts,
            const In<float>& priors, const In<float>& values, int capacity) {
        auto check = [&](const py::array& a, int cols, const char* name) {
            if (a.size() < py::ssize_t(capacity) * cols) throw py::value_error(std::string("buffer too small: ") + name);
        };
        check(boards, SQUARES, "boards"), check(scalars, N_SCALARS, "scalars");
        check(moves, MAX_MOVES, "moves"), check(counts, 1, "counts");
        check(priors, MAX_MOVES, "priors"), check(values, 1, "values");
        batch.boards = boards.mutable_data(), batch.scalars = scalars.mutable_data();
        batch.moves = moves.mutable_data(), batch.counts = counts.mutable_data();
        batch.capacity = capacity;
        results.priors = priors.data(), results.values = values.data();
    }
};

// A single tree, for playing or analysing one game.
struct Searcher {
    Position pos, scratch;
    Tree tree;
    Config cfg;
    Rng rng;
    Searcher(const Position& p, Config c, uint64_t seed) : pos(p), cfg(c), rng(seed) {}

    int step(Buffers& b, int target) {
        if (tree.has_pending()) tree.receive(b.results);
        b.batch.size = 0;
        while (b.batch.size < cfg.leaves && tree.visits() < target &&
               tree.simulate(pos, scratch, cfg, b.batch) != Tree::COLLISION) {}
        return b.batch.size;
    }
    void play(Move m) {
        if (tree.has_pending()) throw std::runtime_error("cannot play while leaves are being evaluated");
        auto l = legal(pos);
        if (std::find(l.begin(), l.end(), m) == l.end()) throw py::value_error("illegal move: " + to_uci(m));
        pos.do_move(m);
        tree.advance(m);
    }
};

template <class T> static py::array_t<T> array(const std::vector<T>& v, int cols = 0) {
    std::vector<py::ssize_t> shape{py::ssize_t(v.size())};
    if (cols) shape = {py::ssize_t(v.size()) / cols, cols};
    py::array_t<T> a(shape);
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

PYBIND11_MODULE(_engine, m) {
    m.attr("SQUARES") = SQUARES;
    m.attr("MAX_MOVES") = MAX_MOVES;
    m.attr("N_SCALARS") = N_SCALARS;
    m.attr("PLANES") = PLANES;
    m.attr("POLICY_SIZE") = POLICY_SIZE;
    m.attr("PASS") = PASS;
    m.def("to_uci", &to_uci);
    m.def("from_uci", &from_uci);
    m.def("policy_index", [](int color, Move mv) {
        if (color < 0 || color > 1 || mv > PASS) throw py::value_error("bad color or move");
        return policy_index(color, mv);
    });
    m.def("mirror_policy", [] { return array(std::vector<uint16_t>(T.mirror_policy, T.mirror_policy + POLICY_SIZE)); },
          "Permutation of the policy under a left-right mirror of the board.");

    py::class_<Position>(m, "Position")
        .def(py::init([](int blue, int red) {
                 if (blue < 0 || blue > 3 || red < 0 || red > 3) throw py::value_error("setups are 0..3");
                 return Position::initial(blue, red);
             }), py::arg("blue") = 2, py::arg("red") = 2, "Setups: 0 won, 1 sang, 2 yang, 3 gwee")
        .def_static("from_fen", &Position::from_fen)
        .def("fen", &Position::to_fen)
        .def("copy", [](const Position& p) { return Position(p); })
        .def_readonly("stm", &Position::stm, "0 = Blue, 1 = Red")
        .def_readonly("ply", &Position::ply)
        .def_readonly("bikjang", &Position::bikjang, "the side to move must break the contact of the generals")
        .def_readonly("over", &Position::over, "the game ended on points (passes, bikjang or repetition)")
        .def("score", [](const Position& p, int c) { return p.score(c & 1); })
        .def("in_check", &Position::in_check)
        .def("repetitions", &Position::repetitions)
        .def("legal_moves", &legal)
        .def("play", [](Position& p, Move mv) {
            auto l = legal(p);
            if (std::find(l.begin(), l.end(), mv) == l.end()) throw py::value_error("illegal move: " + to_uci(mv));
            p.do_move(mv);
        })
        .def("force", [](Position& p, Move mv) {
            if (mv > PASS || (mv != PASS && !p.board[move_from(mv)])) throw py::value_error("no piece to move");
            if (mv != PASS && move_from(mv) == move_to(mv)) throw py::value_error("use PASS");
            if (mv != PASS && p.board[move_to(mv)] % 7 == 3) throw py::value_error("captures a general");
            p.do_move(mv);
        }, "Play a move without checking its legality (to replay external games).")
        .def("winner", [](const Position& p, int max_ply) {
            int w = p.adjudicate(max_ply);
            if (w < 0 && legal(p).empty()) w = p.stm ^ 1;
            return w;
        }, py::arg("max_ply") = 200, "-1 while the game is not over")
        .def("encode", [](const Position& p, int max_ply) {
            py::array_t<uint8_t> b(SQUARES);
            py::array_t<float> s(N_SCALARS);
            p.encode(b.mutable_data(), s.mutable_data(), max_ply);
            return py::make_tuple(b, s);
        }, py::arg("max_ply") = 200)
        .def("perft", &Position::perft, py::call_guard<py::gil_scoped_release>());

    py::class_<Config>(m, "Config")
        .def(py::init<>())
#define F(name) .def_readwrite(#name, &Config::name)
        F(full_sims) F(fast_sims) F(full_prob) F(leaves) F(c_puct) F(c_puct_base) F(fpu_reduction)
        F(dirichlet_total) F(dirichlet_eps) F(temperature_plies) F(max_ply) F(resign)
        F(resign_disabled);
#undef F

    py::class_<Searcher>(m, "Searcher")
        .def(py::init<const Position&, Config, uint64_t>(), py::arg("position"), py::arg("config"), py::arg("seed") = 0)
        .def_property_readonly("capacity", [](const Searcher& s) { return s.cfg.leaves; })
        .def_readonly("position", &Searcher::pos)
        .def("step", [](Searcher& s, int target, In<uint8_t> b, In<float> sc, In<int16_t> mv, In<int16_t> n,
                        In<float> pr, In<float> v) {
            Buffers buf(b, sc, mv, n, pr, v, s.cfg.leaves);
            return s.step(buf, target);
        })
        .def("play", &Searcher::play)
        .def("best", [](Searcher& s, float temperature) {
            if (!s.tree.expanded()) throw std::runtime_error("nothing searched yet");
            return s.tree.choose(temperature, s.rng);
        }, py::arg("temperature") = 0.f)
        .def("value", [](const Searcher& s) { return s.tree.expanded() ? s.tree.root_value() : 0.f; })
        .def("visits", [](const Searcher& s) { return s.tree.visits(); })
        .def("info", [](const Searcher& s) {
            std::vector<std::tuple<Move, int, float, float>> out;
            s.tree.for_root([&](Move mv, int n, float p, float q) { out.emplace_back(mv, n, p, q); });
            return out;
        }, "(move, visits, prior, value) for each legal move");

    py::class_<GamePool>(m, "GamePool")
        .def(py::init<Config, int, int, int, bool, uint64_t>(), py::arg("config"), py::arg("games"),
             py::arg("groups") = 3, py::arg("threads") = 1, py::arg("match") = false, py::arg("seed") = 0)
        .def_property_readonly("capacity", &GamePool::capacity)
        .def("all_over", &GamePool::all_over)
        .def("step", [](GamePool& g, int group, In<uint8_t> b, In<float> sc, In<int16_t> mv, In<int16_t> n,
                        In<float> pr, In<float> v) {
            Buffers buf(b, sc, mv, n, pr, v, g.capacity());
            py::gil_scoped_release release;
            return g.step(group, buf.results, buf.batch);
        }, "Consume the results of the group's previous batch and fill the next one.")
        .def("stats", [](const GamePool& g) {
            Stats s = g.stats();
            return py::dict(py::arg("rows") = s.rows, py::arg("sims") = s.sims, py::arg("moves") = s.moves,
                            py::arg("games") = s.games);
        })
        .def("drain", [](GamePool& g) {
            auto [s, recs] = g.drain();
            py::dict d;
            d["boards"] = array(s.boards, SQUARES);
            d["scalars"] = array(s.scalars, N_SCALARS);
            d["z"] = array(s.z);
            d["q"] = array(s.q);
            d["policy_len"] = array(s.policy_len);
            d["policy_index"] = array(s.policy_index);
            d["policy_visits"] = array(s.policy_visits);
            py::list games;
            for (const GameRecord& r : recs) {
                std::vector<std::string> moves;
                for (Move mv : r.moves) moves.push_back(to_uci(mv));
                games.append(py::dict(py::arg("fen") = r.fen, py::arg("moves") = moves, py::arg("winner") = r.winner,
                                      py::arg("plies") = r.plies, py::arg("resigned") = r.resigned,
                                      py::arg("false_resign") = r.false_resign, py::arg("net0_is_blue") = r.net0_is_blue));
            }
            return py::make_tuple(d, games);
        }, "Positions and records of the games finished since the last call.");
}
