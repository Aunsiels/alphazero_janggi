// Janggi rules: bitboards + precomputed line-attack tables.
//
// Match rules of the Korea Janggi Association (points system, no draws):
// - passing is allowed at any time out of check; two passes in a row end the game on points;
// - bikjang: when a move leaves the generals facing each other, the game ends on points unless the
//   opponent breaks the contact. It only counts if both sides have fewer than 30 points, or if the
//   general made it by capturing;
// - creating a position for the third time is illegal, or ends the game on points when both sides
//   have fewer than 30 points.
//
// Squares are rank * 9 + file (0..89); Blue (Cho) starts on ranks 0-3 and moves first.
// Sliding pieces look their moves up in tables indexed by the occupancy of their rank/file, which
// the position maintains incrementally (the "rotated bitboard" idea from chess engines).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace janggi {

using BB = unsigned __int128;
using Move = uint16_t;  // from * 90 + to, or PASS

constexpr int SQUARES = 90, FILES = 9, RANKS = 10;
constexpr Move PASS = 8100;
constexpr int PLANES = 58;
constexpr int POLICY_SIZE = PLANES * SQUARES + 1;  // the last index is "pass"
constexpr int MAX_MOVES = 192;                     // above any reachable number of legal moves
constexpr int MAX_HISTORY = 1024;
constexpr int N_SCALARS = 8;
constexpr int MAX_REPETITIONS = 3;
constexpr int LOW_POINTS = 30;  // without Red's 1.5 bonus

enum Color : int { BLUE = 0, RED = 1 };
enum Piece : int { SOLDIER, CANNON, GENERAL, CHARIOT, ELEPHANT, HORSE, GUARD };
constexpr int POINTS[7] = {2, 7, 0, 13, 3, 5, 3};
constexpr const char* FEN_CHARS = "PCKRBNApckrbna";

constexpr BB bit(int s) { return BB(1) << s; }
inline int lsb(BB b) {
    uint64_t lo = uint64_t(b);
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(uint64_t(b >> 64));
}
inline int pop(BB& b) {
    int s = lsb(b);
    b &= b - 1;
    return s;
}
inline int move_from(Move m) { return m / SQUARES; }
inline int move_to(Move m) { return m % SQUARES; }
inline Move make_move(int from, int to) { return Move(from * SQUARES + to); }

struct Leaper {  // one way to reach `to`, legal only if all `block` squares are empty
    BB block;
    int8_t from, to;
};

struct Tables {
    uint16_t slide[10][1024];           // chariot moves on a line, given its occupancy
    uint16_t hop[2][10][1024];          // cannon moves per direction (screen included in occupancy)
    uint16_t screen[2][10][1024];       // the piece the cannon jumps over, per direction
    BB spread[1024];                    // 10-bit file pattern -> bitboard on file 0
    BB soldier[2][SQUARES], soldier_from[2][SQUARES];
    BB palace[SQUARES];                 // general / guard moves
    int8_t center[SQUARES], opposite[SQUARES];  // palace diagonals from a corner, or -1
    BB corners[SQUARES];                // the four corners, if the square is a palace center
    Leaper horse[SQUARES][8], elephant[SQUARES][8];
    int n_horse[SQUARES], n_elephant[SQUARES];
    Leaper horse_to[SQUARES][8], elephant_to[SQUARES][8];  // same, indexed by destination
    int n_horse_to[SQUARES], n_elephant_to[SQUARES];
    BB horse_from[SQUARES], elephant_from[SQUARES];
    BB horse_blocks[SQUARES], elephant_blocks[SQUARES];    // squares able to block an attack here
    BB diagonals[SQUARES];              // palace diagonal squares on which a slider can attack here
    uint64_t zobrist[14][SQUARES], zobrist_red;
    uint16_t policy[2][SQUARES * SQUARES];  // canonical (side to move at the bottom) policy index
    uint16_t mirror_policy[POLICY_SIZE];    // left-right mirror of a policy index

    static bool in(int r, int f) { return r >= 0 && r < RANKS && f >= 0 && f < FILES; }

    static int plane(int from, int to) {
        int dr = to / 9 - from / 9, df = to % 9 - from % 9;
        if (df == 0) return dr > 0 ? dr - 1 : dr < 0 ? -dr + 8 : -1;
        if (dr == 0) return df > 0 ? df + 17 : -df + 25;
        int ar = dr < 0 ? -dr : dr, af = df < 0 ? -df : df;
        int west = df < 0, south = dr < 0;
        if (ar == 1 && af == 1) return 34 + 2 * west + south;
        if (ar == 2 && af == 2) return 38 + 2 * west + south;
        if (ar == 2 && af == 1) return 42 + 2 * west + south;
        if (ar == 1 && af == 2) return 46 + 2 * south + west;
        if (ar == 3 && af == 2) return 50 + 2 * west + south;
        if (ar == 2 && af == 3) return 54 + 2 * south + west;
        return -1;
    }

    Tables() {
        std::memset(static_cast<void*>(this), 0, sizeof *this);
        for (int p = 0; p < 10; ++p)
            for (int occ = 0; occ < 1024; ++occ)
                for (int d = 0; d < 2; ++d) {
                    int step = d ? -1 : 1, seen = 0;
                    for (int q = p + step; q >= 0 && q < 10; q += step) {
                        bool full = occ >> q & 1;
                        if (!seen) slide[p][occ] |= 1 << q;
                        else hop[d][p][occ] |= 1 << q;
                        if (full && !seen) screen[d][p][occ] = 1 << q;
                        if (full && ++seen == 2) break;
                    }
                }
        for (int o = 0; o < 1024; ++o)
            for (int r = 0; r < 10; ++r)
                if (o >> r & 1) spread[o] |= bit(9 * r);

        std::memset(center, -1, sizeof center);
        std::memset(opposite, -1, sizeof opposite);
        for (int base : {0, 7}) {
            int c = (base + 1) * 9 + 4;
            for (int r = base; r < base + 3; ++r)
                for (int f = 3; f < 6; ++f) {
                    int s = r * 9 + f;
                    bool orth_only = (r == base + 1) != (f == 4);
                    for (int dr = -1; dr <= 1; ++dr)
                        for (int df = -1; df <= 1; ++df) {
                            if ((!dr && !df) || (orth_only && dr && df)) continue;
                            int nr = r + dr, nf = f + df;
                            if (nr >= base && nr < base + 3 && nf > 2 && nf < 6) palace[s] |= bit(nr * 9 + nf);
                        }
                    if (r != base + 1 && f != 4) {
                        center[s] = c;
                        opposite[s] = 2 * c - s;
                        corners[c] |= bit(s);
                        diagonals[s] = bit(c) | bit(2 * c - s);
                    }
                }
            diagonals[c] = corners[c];
        }

        for (int s = 0; s < SQUARES; ++s) {
            int r = s / 9, f = s % 9;
            for (int c = 0; c < 2; ++c) {
                int up = c == BLUE ? 1 : -1;
                auto add = [&](int nr, int nf) {
                    if (in(nr, nf)) soldier[c][s] |= bit(nr * 9 + nf), soldier_from[c][nr * 9 + nf] |= bit(s);
                };
                add(r, f - 1), add(r, f + 1), add(r + up, f);
                int entry = c == BLUE ? 7 : 2;  // first rank of the enemy palace
                bool mid = r == entry + up && f == 4;
                if (mid || (r == entry && f == 3)) add(r + up, f + 1);
                if (mid || (r == entry && f == 5)) add(r + up, f - 1);
            }
            for (int sr : {-1, 1})
                for (int sf : {-1, 1})
                    for (int vertical = 0; vertical < 2; ++vertical) {
                        int lr = vertical ? sr : 0, lf = vertical ? 0 : sf;  // first, orthogonal, step
                        int hr = r + lr + sr, hf = f + lf + sf;
                        int er = hr + sr, ef = hf + sf;
                        if (!in(hr, hf)) continue;
                        BB leg = bit((r + lr) * 9 + f + lf);
                        int h = hr * 9 + hf;
                        Leaper lp{leg, int8_t(s), int8_t(h)};
                        horse[s][n_horse[s]++] = lp;
                        horse_to[h][n_horse_to[h]++] = lp;
                        horse_from[h] |= bit(s), horse_blocks[h] |= leg;
                        if (!in(er, ef)) continue;
                        int e = er * 9 + ef;
                        Leaper le{leg | bit(h), int8_t(s), int8_t(e)};
                        elephant[s][n_elephant[s]++] = le;
                        elephant_to[e][n_elephant_to[e]++] = le;
                        elephant_from[e] |= bit(s), elephant_blocks[e] |= le.block;
                    }
        }

        uint64_t x = 0x9E3779B97F4A7C15ull;
        for (auto& row : zobrist)
            for (auto& z : row) {  // splitmix64
                uint64_t y = (x += 0x9E3779B97F4A7C15ull);
                y = (y ^ (y >> 30)) * 0xBF58476D1CE4E5B9ull;
                y = (y ^ (y >> 27)) * 0x94D049BB133111EBull;
                z = y ^ (y >> 31);
            }
        zobrist_red = x * 0xD6E8FEB86659FD93ull;

        std::memset(policy, 0xff, sizeof policy);
        auto mir = [](int s) { return s / 9 * 9 + 8 - s % 9; };
        for (int a = 0; a < SQUARES; ++a)
            for (int b = 0; b < SQUARES; ++b) {
                int p = plane(a, b);
                if (p < 0) continue;
                policy[BLUE][a * SQUARES + b] = p * SQUARES + a;
                policy[RED][(89 - a) * SQUARES + 89 - b] = p * SQUARES + a;
            }
        for (int i = 0; i < POLICY_SIZE; ++i) mirror_policy[i] = i;
        for (int a = 0; a < SQUARES; ++a)
            for (int b = 0; b < SQUARES; ++b)
                if (plane(a, b) >= 0)
                    mirror_policy[policy[0][a * SQUARES + b]] = policy[0][mir(a) * SQUARES + mir(b)];
    }
};
inline const Tables T;

inline int policy_index(int color, Move m) { return m == PASS ? POLICY_SIZE - 1 : T.policy[color][m]; }

struct MoveList {
    Move m[256];
    int n = 0;
    void add(Move x) { m[n++] = x; }
};

class Position {
public:
    BB pieces[2][7];
    BB color[2];
    uint8_t board[SQUARES];  // 0 = empty, otherwise 1 + type + 7 * color
    uint16_t rank_occ[RANKS], file_occ[FILES];
    int points[2];
    uint64_t key;
    int stm, ply;
    bool passed;   // the last move was a pass
    bool bikjang;  // the side to move must break the contact of the generals
    bool over;     // the game ended on points
    int hist_len, irreversible, last_repeated;

    struct Entry { uint64_t key; int count; };
    Entry hist[MAX_HISTORY];
    static constexpr size_t head() { return offsetof(Position, hist); }

    Position() { clear(); }
    Position(const Position& o) { *this = o; }
    Position& operator=(const Position& o) {
        if (this == &o) return *this;
        std::memcpy(static_cast<void*>(this), &o, head());
        // Positions before the last irreversible move can never come back.
        std::memcpy(hist + o.irreversible, o.hist + o.irreversible,
                    sizeof(Entry) * (o.hist_len - o.irreversible));
        return *this;
    }

    void clear() { std::memset(static_cast<void*>(this), 0, head()); last_repeated = -1; }

    // Setups: 0 won, 1 sang, 2 yang, 3 gwee (same meaning as in the Python code)
    static Position initial(int blue, int red) {
        static const char* B[4] = {"RNBA1ABNR", "RNBA1ANBR", "RBNA1ANBR", "RBNA1ABNR"};
        static const char* R[4] = {"rnba1abnr", "rbna1abnr", "rbna1anbr", "rnba1anbr"};
        return from_fen(std::string(R[red]) + "/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/" + B[blue] +
                        " w - - 0 1");
    }

    static Position from_fen(const std::string& fen) {
        Position p;
        int r = 9, f = 0;
        size_t i = 0;
        for (; i < fen.size() && fen[i] != ' '; ++i) {
            char c = fen[i];
            if (c == '/') { --r, f = 0; continue; }
            if (c >= '1' && c <= '9') { f += c - '0'; continue; }
            const char* q = std::strchr(FEN_CHARS, c);
            if (!q || !Tables::in(r, f)) throw std::invalid_argument("bad FEN: " + fen);
            p.put(r * 9 + f++, int(q - FEN_CHARS) + 1);
        }
        if (single(p.pieces[0][GENERAL]) + single(p.pieces[1][GENERAL]) != 2)
            throw std::invalid_argument("FEN needs one general per side");
        if (i + 1 < fen.size() && fen[i + 1] == 'b') p.stm = RED, p.key ^= T.zobrist_red;
        size_t last = fen.find_last_of(' ');
        int full = 1;
        if (last != std::string::npos && last > i) full = std::max(1, std::atoi(fen.c_str() + last + 1));
        p.ply = 2 * (full - 1) + p.stm;
        p.hist[p.hist_len++] = {p.key, 1};
        p.bikjang = p.facing() && p.low_points();
        return p;
    }

    std::string to_fen() const {
        std::string s;
        for (int r = 9; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 9; ++f) {
                int c = board[r * 9 + f];
                if (!c) { ++empty; continue; }
                if (empty) s += char('0' + empty), empty = 0;
                s += FEN_CHARS[c - 1];
            }
            if (empty) s += char('0' + empty);
            if (r) s += '/';
        }
        return s + (stm == BLUE ? " w" : " b") + " - - 0 " + std::to_string(ply / 2 + 1);
    }

    BB occupied() const { return color[0] | color[1]; }
    int general(int c) const { return pieces[c][GENERAL] ? lsb(pieces[c][GENERAL]) : -1; }
    double score(int c) const { return points[c] + (c == RED ? 1.5 : 0.0); }
    bool low_points() const { return points[0] < LOW_POINTS && points[1] < LOW_POINTS; }
    bool facing() const {
        int a = general(BLUE), b = general(RED);
        if (a % 9 != b % 9) return false;
        int lo = std::min(a, b) / 9, hi = std::max(a, b) / 9;
        return !(file_occ[a % 9] & ((1 << hi) - (2 << lo)));
    }
    int repetitions() const { return hist[hist_len - 1].count; }

    bool in_check() const {
        int g = general(stm);
        return attacked(g, stm ^ 1, rank_occ[g / 9], file_occ[g % 9], occupied(),
                        pieces[0][CANNON] | pieces[1][CANNON], ~BB(0));
    }

    // All legal moves, including PASS out of check. An empty list means checkmate.
    void legal_moves(MoveList& out) const {
        const int us = stm, them = us ^ 1, g = general(us);
        const BB own = color[us], occ = occupied(), cannons = pieces[0][CANNON] | pieces[1][CANNON];
        const bool check = in_check();

        // A move of another piece can only expose the general if it leaves or enters one of these.
        BB danger = 0;
        BB sliders = pieces[them][CHARIOT] | pieces[them][CANNON];
        BB rank = BB(511) << (g / 9 * 9), file = T.spread[1023] << (g % 9);
        if (sliders & rank) danger |= rank;
        if (sliders & file) danger |= file;
        if (sliders & T.diagonals[g]) danger |= T.diagonals[g];
        if (pieces[them][HORSE] & T.horse_from[g]) danger |= T.horse_blocks[g];
        if (pieces[them][ELEPHANT] & T.elephant_from[g]) danger |= T.elephant_blocks[g];
        const bool repeated = last_repeated >= irreversible && !low_points();

        auto emit = [&](int s, BB targets, int piece) {
            targets &= ~own;
            const bool all = check || piece == GENERAL || (danger & bit(s));
            while (targets) {
                int t = pop(targets);
                if ((all || (danger & bit(t))) && exposes(s, t, piece == GENERAL ? t : g, occ)) continue;
                if (repeated && forbidden_repetition(s, t, piece)) continue;
                out.add(make_move(s, t));
            }
        };

        BB b;
        for (b = pieces[us][SOLDIER]; b;) { int s = pop(b); emit(s, T.soldier[us][s], SOLDIER); }
        for (b = pieces[us][CANNON]; b;) { int s = pop(b); emit(s, hops(s, rank_occ[s / 9], file_occ[s % 9], occ, cannons) & ~cannons, CANNON); }
        for (b = pieces[us][CHARIOT]; b;) { int s = pop(b); emit(s, slides(s, rank_occ[s / 9], file_occ[s % 9], occ), CHARIOT); }
        for (b = pieces[us][HORSE]; b;) { int s = pop(b); emit(s, leaps(T.horse[s], T.n_horse[s], occ), HORSE); }
        for (b = pieces[us][ELEPHANT]; b;) { int s = pop(b); emit(s, leaps(T.elephant[s], T.n_elephant[s], occ), ELEPHANT); }
        for (b = pieces[us][GUARD]; b;) { int s = pop(b); emit(s, T.palace[s], GUARD); }
        emit(g, T.palace[g], GENERAL);
        if (!check) out.add(PASS);
    }

    void do_move(Move m) {
        if (hist_len >= MAX_HISTORY) throw std::runtime_error("game too long");
        bool irrev = false, general_took = false;
        if (m != PASS) {
            int s = move_from(m), t = move_to(m), pc = board[s];
            if (board[t]) take(t), irrev = true, general_took = (pc - 1) % 7 == GENERAL;
            if ((pc - 1) % 7 == SOLDIER && s / 9 != t / 9) irrev = true;  // soldiers never go back
            take(s);
            put(t, pc);
        }
        stm ^= 1;
        key ^= T.zobrist_red;
        ++ply;
        if (irrev) irreversible = hist_len;
        int count = 1;
        for (int i = hist_len - 1; i >= irreversible; --i)
            if (hist[i].key == key) { count += hist[i].count; break; }
        if (count >= 2) last_repeated = hist_len;
        hist[hist_len++] = {key, count};

        const bool contact = facing(), low = low_points();
        if ((m == PASS && passed) || (bikjang && contact) || (low && count >= MAX_REPETITIONS)) over = true;
        passed = m == PASS;
        bikjang = contact && (low || general_took);
    }

    // Winner on points if the game is over or too long, -1 if it goes on. Checkmate is detected
    // separately, as "no legal move".
    int adjudicate(int max_ply) const {
        if (over || ply >= max_ply) return score(BLUE) > score(RED) ? BLUE : RED;
        return -1;
    }

    // Board seen from the side to move: 0 empty, 1-7 own pieces, 8-14 opponent pieces.
    void encode(uint8_t* sq, float* scalars, int max_ply) const {
        if (stm == BLUE) std::memcpy(sq, board, SQUARES);
        else
            for (int s = 0; s < SQUARES; ++s) {
                int c = board[89 - s];
                sq[s] = !c ? 0 : c > 7 ? c - 7 : c + 7;
            }
        scalars[0] = float(stm);
        scalars[1] = float(ply) / max_ply;
        scalars[2] = repetitions() >= 2;
        scalars[3] = float(score(stm)) / 72.f;
        scalars[4] = float(score(stm ^ 1)) / 72.f;
        scalars[5] = passed;
        scalars[6] = bikjang;
        scalars[7] = low_points();
    }

    uint64_t perft(int depth) const {
        MoveList l;
        legal_moves(l);
        if (depth <= 1) return depth == 1 ? l.n : 1;
        uint64_t n = 0;
        for (int i = 0; i < l.n; ++i) {
            Position p(*this);
            p.do_move(l.m[i]);
            n += p.perft(depth - 1);
        }
        return n;
    }

private:
    static bool single(BB b) { return b && !(b & (b - 1)); }

    void put(int s, int code) {
        int c = (code - 1) / 7, t = (code - 1) % 7;
        board[s] = uint8_t(code);
        pieces[c][t] |= bit(s), color[c] |= bit(s);
        rank_occ[s / 9] |= 1 << s % 9, file_occ[s % 9] |= 1 << s / 9;
        points[c] += POINTS[t];
        key ^= T.zobrist[code - 1][s];
    }
    void take(int s) {
        int code = board[s], c = (code - 1) / 7, t = (code - 1) % 7;
        board[s] = 0;
        pieces[c][t] &= ~bit(s), color[c] &= ~bit(s);
        rank_occ[s / 9] &= ~(1 << s % 9), file_occ[s % 9] &= ~(1 << s / 9);
        points[c] -= POINTS[t];
        key ^= T.zobrist[code - 1][s];
    }

    static BB slides(int s, int rocc, int focc, BB occ) {
        int r = s / 9, f = s % 9;
        BB a = BB(T.slide[f][rocc] & 511) << (9 * r) | T.spread[T.slide[r][focc]] << f | T.corners[s];
        if (T.center[s] >= 0) {
            a |= bit(T.center[s]);
            if (!(occ & bit(T.center[s]))) a |= bit(T.opposite[s]);
        }
        return a;
    }

    // Cannon moves; the caller removes cannons from the destinations when needed.
    static BB hops(int s, int rocc, int focc, BB occ, BB cannons) {
        int r = s / 9, f = s % 9;
        BB a = 0;
        for (int d = 0; d < 2; ++d) {
            int h = T.hop[d][f][rocc] & 511;
            if (h && !(BB(T.screen[d][f][rocc]) << (9 * r) & cannons)) a |= BB(h) << (9 * r);
            h = T.hop[d][r][focc];
            if (h && !(T.spread[T.screen[d][r][focc]] << f & cannons)) a |= T.spread[h] << f;
        }
        if (T.center[s] >= 0 && (occ & ~cannons & bit(T.center[s]))) a |= bit(T.opposite[s]);
        return a;
    }

    static BB leaps(const Leaper* l, int n, BB occ) {
        BB a = 0;
        for (int i = 0; i < n; ++i)
            if (!(l[i].block & occ)) a |= bit(l[i].to);
        return a;
    }

    // Is square g attacked by color c? `alive` masks out a piece that was just captured.
    bool attacked(int g, int c, int rocc, int focc, BB occ, BB cannons, BB alive) const {
        const BB* p = pieces[c];
        if (T.soldier_from[c][g] & p[SOLDIER] & alive) return true;
        BB h = p[HORSE] & alive;
        if (h & T.horse_from[g])
            for (int i = 0; i < T.n_horse_to[g]; ++i)
                if ((h & bit(T.horse_to[g][i].from)) && !(T.horse_to[g][i].block & occ)) return true;
        BB e = p[ELEPHANT] & alive;
        if (e & T.elephant_from[g])
            for (int i = 0; i < T.n_elephant_to[g]; ++i)
                if ((e & bit(T.elephant_to[g][i].from)) && !(T.elephant_to[g][i].block & occ)) return true;
        // Slider attacks are symmetric: look from the general outwards.
        if (slides(g, rocc, focc, occ) & p[CHARIOT] & alive) return true;
        return p[CANNON] & alive & hops(g, rocc, focc, occ, cannons);
    }

    // Would moving s -> t leave our general (on g after the move) attacked?
    bool exposes(int s, int t, int g, BB occ) const {
        int rocc = rank_occ[g / 9], focc = file_occ[g % 9];
        if (s / 9 == g / 9) rocc &= ~(1 << s % 9);
        if (s % 9 == g % 9) focc &= ~(1 << s / 9);
        if (t / 9 == g / 9) rocc |= 1 << t % 9;
        if (t % 9 == g % 9) focc |= 1 << t / 9;
        BB cannons = (pieces[0][CANNON] | pieces[1][CANNON]) & ~bit(t);
        if (cannons & bit(s)) cannons ^= bit(s) | bit(t);
        return attacked(g, stm ^ 1, rocc, focc, (occ & ~bit(s)) | bit(t), cannons, ~bit(t));
    }

    bool forbidden_repetition(int s, int t, int piece) const {
        if (board[t] || (piece == SOLDIER && s / 9 != t / 9)) return false;
        int code = board[s] - 1;
        uint64_t k = key ^ T.zobrist[code][s] ^ T.zobrist[code][t] ^ T.zobrist_red;
        for (int i = hist_len - 1; i >= irreversible; --i)
            if (hist[i].key == k) return hist[i].count >= MAX_REPETITIONS - 1;
        return false;
    }
};

}  // namespace janggi
