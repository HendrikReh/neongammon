// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bindings_common.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "bgbot/direct_cubeful.h"

namespace bgbot::python {
namespace {

class ProgressBridge {
public:
    ProgressBridge(py::object cb, std::function<void()> cancel)
        : cb_(std::move(cb)), cancel_(std::move(cancel)) {}
    ProgressBridge(const ProgressBridge&) = delete;
    ProgressBridge& operator=(const ProgressBridge&) = delete;

    RolloutProgressCallback callback() {
        if (cb_.is_none()) return nullptr;
        return [this](int completed, int total) {
            if (failed_.load(std::memory_order_acquire)) return;
            py::gil_scoped_acquire acquire;
            try {
                cb_(completed, total);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu_);
                if (!err_) err_ = std::current_exception();
                failed_.store(true, std::memory_order_release);
                if (cancel_) cancel_();
            }
        };
    }

    bool failed() const { return failed_.load(std::memory_order_acquire); }

    void rethrow_if_failed() const {
        if (err_) std::rethrow_exception(err_);
    }

private:
    py::object cb_;
    std::function<void()> cancel_;
    std::atomic<bool> failed_{false};
    std::mutex mu_;
    std::exception_ptr err_;
};

// Accepts centered/player/opponent in any case, 0/1/2, or a CubeOwner.
// Anything else raises ValueError.
CubeOwner parse_owner(const py::handle& owner) {
    PyObject* const o = owner.ptr();
    long code = -1;
    if (PyUnicode_Check(o)) {
        static constexpr const char* names[] = {"centered", "player", "opponent"};
        for (int i = 0; i < 3; ++i) {
            const Py_ssize_t len = static_cast<Py_ssize_t>(std::strlen(names[i]));
            if (PyUnicode_GetLength(o) != len) continue;
            Py_ssize_t k = 0;
            while (k < len) {
                const Py_UCS4 c = PyUnicode_ReadChar(o, k);
                const Py_UCS4 lower = (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c;
                if (lower != static_cast<Py_UCS4>(names[i][k])) break;
                ++k;
            }
            if (k == len) { code = i; break; }
        }
    } else if (PyLong_CheckExact(o)) {  // not bool
        int overflow = 0;
        code = PyLong_AsLongAndOverflow(o, &overflow);
        if (overflow != 0) code = -1;
    } else if (py::isinstance<CubeOwner>(owner)) {
        code = static_cast<long>(py::cast<CubeOwner>(owner));
    }
    if (code < 0 || code > 2) {
        throw py::value_error("Invalid cube owner " + std::string(py::repr(owner)) +
                              ". Expected centered, player, or opponent.");
    }
    return static_cast<CubeOwner>(code);
}

Board parse_board_handle(const py::handle& board_obj) {
    Board b{};
    if (PyList_CheckExact(board_obj.ptr()) && PyList_GET_SIZE(board_obj.ptr()) == 26) {
        for (int i = 0; i < 26; ++i) {
            // Checked access: an item's __index__ may have shortened the list.
            PyObject* const item = PyList_GetItem(board_obj.ptr(), i);
            if (!item) throw py::error_already_set();
            const long v = PyLong_AsLong(item);
            if (v == -1 && PyErr_Occurred()) throw py::error_already_set();
            b[i] = static_cast<int>(v);
            if (b[i] != v) throw py::value_error("Board value out of range: " + std::to_string(v));
        }
        return b;
    }
    return list_to_board(py::cast<std::vector<int>>(board_obj));
}

// Owns a new reference from the C API, or throws the error it reported.
py::object checked(PyObject* o) {
    if (!o) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(o);
}

py::bytes make_bytes(const void* data, size_t size) {
    return py::reinterpret_steal<py::bytes>(
        checked(PyBytes_FromStringAndSize(static_cast<const char*>(data), static_cast<Py_ssize_t>(size))).release());
}

// The caller fills the contents before anything else can see the object.
py::bytes make_uninitialized_bytes(size_t size) { return make_bytes(nullptr, size); }

// A string that lives as long as the process.
PyObject* interned(const char* text) { return checked(PyUnicode_InternFromString(text)).release().ptr(); }

py::object make_int(int v) {
    static const std::array<PyObject*, 65> small = [] {  // -16..48
        std::array<PyObject*, 65> a{};
        for (int i = 0; i < 65; ++i) a[static_cast<size_t>(i)] = checked(PyLong_FromLong(i - 16)).release().ptr();
        return a;
    }();
    if (v >= -16 && v <= 48) return py::reinterpret_borrow<py::object>(small[static_cast<size_t>(v + 16)]);
    return checked(PyLong_FromLong(v));
}

py::object make_float(double v) { return checked(PyFloat_FromDouble(v)); }

py::object make_board_list(const Board& b) {
    py::object out = checked(PyList_New(26));
    for (int k = 0; k < 26; ++k) PyList_SET_ITEM(out.ptr(), k, make_int(b[k]).release().ptr());
    return out;
}

// The packs hold what a lazy Python result needs to compute its probabilities
// later. Python only passes them back, but they arrive as plain bytes, so every
// size, index and enum in them is checked before use.
using CubePack = DirectCubefulEngine::V6LazyCubePack;
using MoveHeader = DirectCubefulEngine::V6LazyMoveHeader;
using MoveItem = DirectCubefulEngine::V6LazyMoveItem;

constexpr size_t PACK0_HEADER = 8;                         // mode, has_cubeless, padding, uint32 move count
constexpr size_t PACK0_PROBS78 = 78 * sizeof(float);       // per move, in three consecutive blocks
constexpr size_t PACK0_PROBS5 = 5 * sizeof(float);
constexpr size_t PACK0_START = 2 * sizeof(int32_t);        // starting cube and owner

std::string_view bytes_view(const py::bytes& bytes) {
    char* data = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(bytes.ptr(), &data, &size) < 0) throw py::error_already_set();
    return {data, static_cast<size_t>(size)};
}

void check_pack_position(const DirectCubefulEngine& eng, const CubeInfo& ci, int spec_id) {
    const int owner = static_cast<int>(ci.owner);
    if (owner < 0 || owner > 2 || ci.gammonless > Gammonless::ZeroPrice ||
        spec_id < 0 || spec_id >= eng.unified_v6().total_specs) {
        throw py::value_error("Corrupt evaluation pack");
    }
}

// The pack's mode, after checking that it holds exactly the moves it claims and
// that idx is one of them.
int check_move_pack(std::string_view pack, int idx) {
    const int mode = pack.empty() ? -1 : static_cast<uint8_t>(pack[0]);
    if (mode != 0 && mode != 1) throw py::value_error("Unknown move pack mode");
    const size_t header = mode == 1 ? sizeof(MoveHeader) : PACK0_HEADER;
    const size_t per_move = mode == 1 ? sizeof(MoveItem) : PACK0_PROBS78 + PACK0_PROBS5 + PACK0_START;
    if (pack.size() < header) throw py::value_error("Truncated move pack");
    static_assert(offsetof(MoveHeader, nm) == 4);          // the same place in both modes
    uint32_t n_moves = 0;
    std::memcpy(&n_moves, pack.data() + 4, sizeof(n_moves));
    if (pack.size() != header + n_moves * per_move) throw py::value_error("Move pack has the wrong size");
    if (idx < 0 || static_cast<uint32_t>(idx) >= n_moves) {
        throw py::value_error("Move index " + std::to_string(idx) + " is out of range for " +
                              std::to_string(n_moves) + " moves");
    }
    return mode;
}

CubeInfo make_direct_ci(const DirectCubefulEngine& eng,
                        int cube_value, CubeOwner ow,
                        int away1, int away2, bool is_crawford,
                        bool jacoby, bool beaver, int max_cube_value,
                        int gammonless_mode)
{
    const bool is_m = (away1 > 0 || away2 > 0);
    CubeInfo ci{};
    ci.cube_value = cube_value;
    ci.owner = ow;
    ci.match = MatchInfo{away1, away2, is_crawford};
    ci.jacoby = is_m ? false : jacoby;
    ci.beaver = is_m ? false : beaver;
    ci.max_cube_value = max_cube_value;
    if (gammonless_mode != 0) {
        if (gammonless_mode < 0 || gammonless_mode > static_cast<int>(Gammonless::ZeroPrice) ||
            !eng.is_v6() || !ci.is_money() || ci.match.is_crawford) {
            throw std::invalid_argument("gammonless requires Stage 13 unlimited play");
        }
        ci.gammonless = static_cast<Gammonless>(gammonless_mode);
        ci.jacoby = false;
    }
    return ci;
}

CubeInfo parse_dict_ci(const DirectCubefulEngine& eng,
                       const py::dict& d,
                       bool default_jacoby,
                       bool default_beaver,
                       int default_max_cube)
{
    const int cv = d.contains("cube_value") ? py::cast<int>(d["cube_value"]) : 1;
    CubeOwner ow = CubeOwner::CENTERED;
    if (d.contains("cube_owner")) {
        ow = parse_owner(d["cube_owner"]);
    }
    const int a1 = d.contains("away1") ? py::cast<int>(d["away1"]) : 0;
    const int a2 = d.contains("away2") ? py::cast<int>(d["away2"]) : 0;
    const bool cr = d.contains("is_crawford") ? py::cast<bool>(d["is_crawford"]) : false;
    const int cap = d.contains("max_cube_value") ? py::cast<int>(d["max_cube_value"]) : default_max_cube;
    const bool jac = d.contains("jacoby") ? py::cast<bool>(d["jacoby"]) : default_jacoby;
    const bool bev = d.contains("beaver") ? py::cast<bool>(d["beaver"]) : default_beaver;
    const int gmode = d.contains("gammonless") ? py::cast<int>(d["gammonless"]) : 0;
    return make_direct_ci(eng, cv, ow, a1, a2, cr, jac, bev, cap, gmode);
}

py::dict recorded_paths_to_dict(const RolloutStrategy::RecordedPaths& rp) {
    using Rec = RolloutStrategy;
    const py::ssize_t n = static_cast<py::ssize_t>(rp.trials.size());
    py::ssize_t s_total = 0, c_total = 0;
    for (const auto& tr : rp.trials) {
        s_total += static_cast<py::ssize_t>(tr.steps.size());
        c_total += static_cast<py::ssize_t>(tr.cands.size());
    }
    constexpr py::ssize_t B = 26, P = NUM_OUTPUTS;

    py::array_t<int32_t> n_steps(n);
    py::array_t<int64_t> step_offset(n);
    py::array_t<uint8_t> end_kind(n);
    py::array_t<int8_t> winner(n);
    py::array_t<uint8_t> multiplier(n);
    py::array_t<bool> jacoby_single(n);
    py::array_t<int32_t> final_cube(n);
    py::array_t<int8_t> final_owner(n);
    py::array_t<int32_t> offered_cube(n);
    py::array_t<double> raw(n);
    py::array_t<double> cl_raw({n, P});
    py::array_t<double> cl_cont_luck({n, P});

    py::array_t<int8_t> board_after({s_total, B});
    py::array_t<uint8_t> dice({s_total, py::ssize_t(2)});
    py::array_t<uint8_t> cube_action(s_total);
    py::array_t<int32_t> cube_value_before(s_total);
    py::array_t<int8_t> cube_owner_before(s_total);
    py::array_t<int32_t> cube_value_after(s_total);
    py::array_t<int8_t> cube_owner_after(s_total);
    py::array_t<bool> can_double_a(s_total);
    py::array_t<float> cd_values({s_total, py::ssize_t(3)});
    py::array_t<float> cd_probs({s_total, P});
    py::array_t<uint8_t> cd_ply(s_total);
    py::array_t<float> probs_after({s_total, P});
    py::array_t<float> value_after(s_total);
    py::array_t<double> luck(s_total);
    py::array_t<double> luck_cl({s_total, P});
    py::array_t<bool> luck_valid(s_total);
    py::array_t<int64_t> cand_offset(s_total);
    py::array_t<uint8_t> cand_count(s_total);
    py::array_t<uint16_t> n_legal(s_total);

    py::array_t<int8_t> cand_board({c_total, B});
    py::array_t<float> cand_equity(c_total);
    py::array_t<float> cand_probs({c_total, P});
    py::array_t<uint8_t> cand_ply(c_total);

    auto* n_steps_p = n_steps.mutable_data();
    auto* step_offset_p = step_offset.mutable_data();
    auto* end_kind_p = end_kind.mutable_data();
    auto* winner_p = winner.mutable_data();
    auto* multiplier_p = multiplier.mutable_data();
    auto* jacoby_single_p = jacoby_single.mutable_data();
    auto* final_cube_p = final_cube.mutable_data();
    auto* final_owner_p = final_owner.mutable_data();
    auto* offered_cube_p = offered_cube.mutable_data();
    auto* raw_p = raw.mutable_data();
    auto* cl_raw_p = cl_raw.mutable_data();
    auto* cl_cont_luck_p = cl_cont_luck.mutable_data();
    auto* board_after_p = board_after.mutable_data();
    auto* dice_p = dice.mutable_data();
    auto* cube_action_p = cube_action.mutable_data();
    auto* cube_value_before_p = cube_value_before.mutable_data();
    auto* cube_owner_before_p = cube_owner_before.mutable_data();
    auto* cube_value_after_p = cube_value_after.mutable_data();
    auto* cube_owner_after_p = cube_owner_after.mutable_data();
    auto* can_double_a_p = can_double_a.mutable_data();
    auto* cd_values_p = cd_values.mutable_data();
    auto* cd_probs_p = cd_probs.mutable_data();
    auto* probs_after_p = probs_after.mutable_data();
    auto* luck_cl_p = luck_cl.mutable_data();
    auto* cd_ply_p = cd_ply.mutable_data();
    auto* value_after_p = value_after.mutable_data();
    auto* luck_p = luck.mutable_data();
    auto* luck_valid_p = luck_valid.mutable_data();
    auto* cand_offset_p = cand_offset.mutable_data();
    auto* cand_count_p = cand_count.mutable_data();
    auto* n_legal_p = n_legal.mutable_data();
    auto* cand_board_p = cand_board.mutable_data();
    auto* cand_equity_p = cand_equity.mutable_data();
    auto* cand_probs_p = cand_probs.mutable_data();
    auto* cand_ply_p = cand_ply.mutable_data();

    int64_t s = 0, c = 0;
    for (py::ssize_t t = 0; t < n; ++t) {
        const Rec::RecordedTrial& tr = rp.trials[static_cast<size_t>(t)];
        n_steps_p[t] = static_cast<int32_t>(tr.steps.size());
        step_offset_p[t] = s;
        end_kind_p[t] = tr.end_kind;
        winner_p[t] = tr.winner;
        multiplier_p[t] = tr.multiplier;
        jacoby_single_p[t] = tr.jacoby_single;
        final_cube_p[t] = tr.final_cube;
        final_owner_p[t] = tr.final_owner;
        offered_cube_p[t] = tr.offered_cube;
        raw_p[t] = tr.raw;
        for (int k = 0; k < P; ++k) {
            cl_raw_p[t * P + k] = tr.cl_raw[static_cast<size_t>(k)];
            cl_cont_luck_p[t * P + k] = tr.cl_cont_luck[static_cast<size_t>(k)];
        }
        size_t ci = 0;
        for (const auto& st : tr.steps) {
            for (int i = 0; i < B; ++i)
                board_after_p[s * B + i] = static_cast<int8_t>(st.board_after[static_cast<size_t>(i)]);
            dice_p[s * 2] = st.die1;
            dice_p[s * 2 + 1] = st.die2;
            cube_action_p[s] = st.cube_action;
            cube_value_before_p[s] = st.cube_value_before;
            cube_owner_before_p[s] = st.cube_owner_before;
            cube_value_after_p[s] = st.cube_value_after;
            cube_owner_after_p[s] = st.cube_owner_after;
            can_double_a_p[s] = st.can_double;
            for (int k = 0; k < 3; ++k) cd_values_p[s * 3 + k] = st.cd_values[static_cast<size_t>(k)];
            for (int k = 0; k < P; ++k) {
                cd_probs_p[s * P + k] = st.cd_probs[static_cast<size_t>(k)];
                probs_after_p[s * P + k] = st.probs_after[static_cast<size_t>(k)];
                luck_cl_p[s * P + k] = st.luck_cl[static_cast<size_t>(k)];
            }
            cd_ply_p[s] = st.cd_ply;
            value_after_p[s] = st.value_after;
            luck_p[s] = st.luck;
            luck_valid_p[s] = st.luck_valid;
            cand_offset_p[s] = c;
            cand_count_p[s] = st.cand_count;
            n_legal_p[s] = st.n_legal;
            for (int j = 0; j < st.cand_count; ++j, ++ci, ++c) {
                const Rec::RecordedCandidate& rc = tr.cands[ci];
                for (int i = 0; i < B; ++i)
                    cand_board_p[c * B + i] = static_cast<int8_t>(rc.board[static_cast<size_t>(i)]);
                cand_equity_p[c] = rc.equity;
                for (int k = 0; k < P; ++k) cand_probs_p[c * P + k] = rc.probs[static_cast<size_t>(k)];
                cand_ply_p[c] = rc.ply;
            }
            ++s;
        }
    }

    py::dict d;
    d["n_trials"] = rp.n_trials;
    d["seed"] = rp.seed;
    d["basis_cube"] = rp.basis_cube;
    d["n_steps"] = n_steps;
    d["step_offset"] = step_offset;
    d["end_kind"] = end_kind;
    d["winner"] = winner;
    d["multiplier"] = multiplier;
    d["jacoby_single"] = jacoby_single;
    d["final_cube"] = final_cube;
    d["final_owner"] = final_owner;
    d["offered_cube"] = offered_cube;
    d["raw"] = raw;
    d["cl_raw"] = cl_raw;
    d["cl_cont_luck"] = cl_cont_luck;
    d["board_after"] = board_after;
    d["dice"] = dice;
    d["cube_action"] = cube_action;
    d["cube_value_before"] = cube_value_before;
    d["cube_owner_before"] = cube_owner_before;
    d["cube_value_after"] = cube_value_after;
    d["cube_owner_after"] = cube_owner_after;
    d["can_double"] = can_double_a;
    d["cd_values"] = cd_values;
    d["cd_probs"] = cd_probs;
    d["cd_ply"] = cd_ply;
    d["probs_after"] = probs_after;
    d["value_after"] = value_after;
    d["luck"] = luck;
    d["luck_cl"] = luck_cl;
    d["luck_valid"] = luck_valid;
    d["cand_offset"] = cand_offset;
    d["cand_count"] = cand_count;
    d["n_legal"] = n_legal;
    d["cand_board"] = cand_board;
    d["cand_equity"] = cand_equity;
    d["cand_probs"] = cand_probs;
    d["cand_ply"] = cand_ply;
    return d;
}

} // namespace

void bind_direct_cubeful(py::module_& m) {
    m.attr("DCFN_SIMD_BACKEND") = std::string(dcfn_v6::simd_backend_name());

    py::class_<CubefulOutcomes>(m, "CubefulOutcomes")
        .def(py::init<>())
        .def_readonly("start_cube", &CubefulOutcomes::start_cube)
        .def_readonly("start_owner", &CubefulOutcomes::start_owner)
        .def_property_readonly("probs78", [](const CubefulOutcomes& o) {
            return std::vector<float>(o.p.begin(), o.p.end());
        })
        .def_property_readonly("probs14", [](const CubefulOutcomes& o) {
            const auto p14 = o.to_probs14();
            return std::vector<float>(p14.begin(), p14.end());
        })
        .def_property_readonly("win", &CubefulOutcomes::win)
        .def_property_readonly("loss", &CubefulOutcomes::loss)
        .def_property_readonly("win_by_pass", &CubefulOutcomes::win_by_pass)
        .def_property_readonly("win_at_bearoff", &CubefulOutcomes::win_at_bearoff)
        .def_property_readonly("loss_by_pass", &CubefulOutcomes::loss_by_pass)
        .def_property_readonly("loss_at_bearoff", &CubefulOutcomes::loss_at_bearoff)
        .def_property_readonly("single_win", &CubefulOutcomes::single_win)
        .def_property_readonly("gammon_only_win", &CubefulOutcomes::gammon_only_win)
        .def_property_readonly("gammon_win", &CubefulOutcomes::gammon_win)
        .def_property_readonly("bg_win", &CubefulOutcomes::bg_win)
        .def_property_readonly("single_loss", &CubefulOutcomes::single_loss)
        .def_property_readonly("gammon_only_loss", &CubefulOutcomes::gammon_only_loss)
        .def_property_readonly("gammon_loss", &CubefulOutcomes::gammon_loss)
        .def_property_readonly("bg_loss", &CubefulOutcomes::bg_loss)
        .def_property_readonly("settled_by_pass", &CubefulOutcomes::settled_by_pass)
        .def_property_readonly("cube_unturned", &CubefulOutcomes::cube_unturned)
        .def_property_readonly("cube_escalated", &CubefulOutcomes::cube_escalated)
        .def_property_readonly("final_owner_centered", &CubefulOutcomes::final_owner_centered)
        .def_property_readonly("final_owner_player", &CubefulOutcomes::final_owner_player)
        .def_property_readonly("final_owner_opponent", &CubefulOutcomes::final_owner_opponent)
        .def_property_readonly("expected_final_cube", &CubefulOutcomes::expected_final_cube)
        .def_property_readonly("expected_cube_turns", &CubefulOutcomes::expected_cube_turns)
        .def_property_readonly("relative_tier_probs", [](const CubefulOutcomes& o) {
            const auto a = o.relative_tier_probs();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("cube_probs", [](const CubefulOutcomes& o) {
            const auto a = o.cube_probs();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("cube_at_least_probs", [](const CubefulOutcomes& o) {
            const auto a = o.cube_at_least_probs();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("win_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.win_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("loss_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.loss_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("win_pass_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.win_pass_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("loss_pass_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.loss_pass_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("win_single_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.win_single_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("win_gammon_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.win_gammon_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("win_bg_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.win_bg_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("loss_single_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.loss_single_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("loss_gammon_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.loss_gammon_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("loss_bg_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.loss_bg_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("owner_centered_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.owner_centered_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("owner_player_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.owner_player_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def_property_readonly("owner_opponent_by_cube", [](const CubefulOutcomes& o) {
            const auto a = o.owner_opponent_by_cube();
            return std::vector<float>(a.begin(), a.end());
        })
        .def("to_dict", [](const CubefulOutcomes& o) {
            static const char* CUBE_KEYS[6] = {"1", "2", "4", "8", "16", "32+"};
            py::dict d;
            d["start_cube"] = o.start_cube;
            d["start_owner"] = (o.start_owner == 1) ? "player" : ((o.start_owner == 2) ? "opponent" : "centered");
            d["win"] = o.win();
            d["loss"] = o.loss();
            d["win_by_pass"] = o.win_by_pass();
            d["win_at_bearoff"] = o.win_at_bearoff();
            d["loss_by_pass"] = o.loss_by_pass();
            d["loss_at_bearoff"] = o.loss_at_bearoff();
            d["single_win"] = o.single_win();
            d["gammon_only_win"] = o.gammon_only_win();
            d["gammon_win"] = o.gammon_win();
            d["bg_win"] = o.bg_win();
            d["single_loss"] = o.single_loss();
            d["gammon_only_loss"] = o.gammon_only_loss();
            d["gammon_loss"] = o.gammon_loss();
            d["bg_loss"] = o.bg_loss();
            d["settled_by_pass"] = o.settled_by_pass();
            d["cube_unturned"] = o.cube_unturned();
            d["cube_escalated"] = o.cube_escalated();
            d["expected_final_cube"] = o.expected_final_cube();
            d["expected_cube_turns"] = o.expected_cube_turns();
            d["final_owner_centered"] = o.final_owner_centered();
            d["final_owner_player"] = o.final_owner_player();
            d["final_owner_opponent"] = o.final_owner_opponent();

            const auto cp = o.cube_probs();
            const auto ge = o.cube_at_least_probs();
            const auto wc = o.win_by_cube();
            const auto lc = o.loss_by_cube();
            const auto wp = o.win_pass_by_cube();
            const auto lp = o.loss_pass_by_cube();
            const auto ws = o.win_single_by_cube();
            const auto wg = o.win_gammon_by_cube();
            const auto wb = o.win_bg_by_cube();
            const auto ls = o.loss_single_by_cube();
            const auto lg = o.loss_gammon_by_cube();
            const auto lb = o.loss_bg_by_cube();
            const auto oc = o.owner_centered_by_cube();
            const auto op = o.owner_player_by_cube();
            const auto oo = o.owner_opponent_by_cube();

            py::dict by_cube;
            for (int a = 0; a < 6; ++a) {
                py::dict row;
                row["prob"] = cp[a];
                row["prob_at_least"] = ge[a];
                row["win"] = wc[a];
                row["loss"] = lc[a];
                row["win_pass"] = wp[a];
                row["loss_pass"] = lp[a];
                row["win_single"] = ws[a];
                row["win_gammon"] = wg[a];
                row["win_bg"] = wb[a];
                row["loss_single"] = ls[a];
                row["loss_gammon"] = lg[a];
                row["loss_bg"] = lb[a];
                row["owner_centered"] = oc[a];
                row["owner_player"] = op[a];
                row["owner_opponent"] = oo[a];
                by_cube[CUBE_KEYS[a]] = row;
            }
            d["by_cube"] = by_cube;
            return d;
        })
        .def_static("from_probs78", [](py::array_t<float, py::array::c_style | py::array::forcecast> p78_arr,
                                       int start_cube,
                                       int start_owner) {
            auto buf = p78_arr.request();
            if (buf.ndim != 1 || buf.shape[0] != CubefulOutcomes::NUM_OUTCOMES) {
                throw std::invalid_argument("from_probs78 expected 1D float array of length 78");
            }
            CubefulOutcomes o{};
            std::memcpy(o.p.data(), buf.ptr, CubefulOutcomes::NUM_OUTCOMES * sizeof(float));
            o.start_cube = std::max(1, start_cube);
            o.start_owner = static_cast<int8_t>(std::clamp(start_owner, 0, 2));
            return o;
        }, py::arg("probs78"), py::arg("start_cube") = 1, py::arg("start_owner") = 0);

    py::class_<DirectCubeDecision>(m, "DirectCubeDecision")
        .def_readonly("equity_nd", &DirectCubeDecision::equity_nd)
        .def_readonly("equity_dt", &DirectCubeDecision::equity_dt)
        .def_readonly("equity_dp", &DirectCubeDecision::equity_dp)
        .def_readonly("optimal_equity", &DirectCubeDecision::optimal_equity)
        .def_readonly("should_double", &DirectCubeDecision::should_double)
        .def_readonly("should_take", &DirectCubeDecision::should_take)
        .def_readonly("is_beaver", &DirectCubeDecision::is_beaver)
        .def_readonly("outcomes_nd", &DirectCubeDecision::outcomes_nd)
        .def_readonly("outcomes_dt", &DirectCubeDecision::outcomes_dt)
        .def_readonly("outcomes_optimal", &DirectCubeDecision::outcomes_optimal)
        .def_readonly("equity_nd_se", &DirectCubeDecision::equity_nd_se)
        .def_readonly("equity_dt_se", &DirectCubeDecision::equity_dt_se)
        .def_readonly("equity_double_gap_se", &DirectCubeDecision::equity_double_gap_se)
        .def_readonly("has_cubeless", &DirectCubeDecision::has_cubeless)
        .def_readonly("probs", &DirectCubeDecision::probs)
        .def_readonly("cubeless_equity", &DirectCubeDecision::cubeless_equity);

    py::class_<DirectMoveEval>(m, "DirectMoveEval")
        .def_property_readonly("board", [](const DirectMoveEval& mv) { return board_to_list(mv.board); })
        .def_readonly("equity", &DirectMoveEval::equity)
        .def_readonly("equity_diff", &DirectMoveEval::equity_diff)
        .def_readonly("outcomes", &DirectMoveEval::outcomes)
        .def_readonly("eval_ply", &DirectMoveEval::eval_ply)
        .def_readonly("std_error", &DirectMoveEval::std_error)
        .def_readonly("has_cubeless", &DirectMoveEval::has_cubeless)
        .def_readonly("probs", &DirectMoveEval::probs)
        .def_readonly("cubeless_equity", &DirectMoveEval::cubeless_equity);

    py::class_<DirectCubefulEngine, std::shared_ptr<DirectCubefulEngine>>(m, "DirectCubefulEngine")
        .def(py::init<>())
        .def(py::init<const std::string&>(), py::arg("dcfn_path"))
        .def(py::init<const std::string&, const std::string&, const std::string&>(),
             py::arg("race_hnfl"), py::arg("cont_hnfl"), py::arg("dcfn_path"))
        .def("is_v4", &DirectCubefulEngine::is_v4)
        .def("is_v5", &DirectCubefulEngine::is_v5)
        .def("is_v6", &DirectCubefulEngine::is_v6)
        .def_property_readonly("simd_backend", [](const DirectCubefulEngine& eng) {
            return std::string(eng.simd_backend());
        }, "Active SIMD kernel backend for Stage 13 (e.g. 'neon_i8mm_fp16').")
        .def_property_readonly("uses_avx_vnni", [](const DirectCubefulEngine& eng) {
            return eng.is_v6() && eng.unified_v6().use_vnni;
        })
        .def("has_cubeless_head", &DirectCubefulEngine::has_cubeless_head)
        .def("load", &DirectCubefulEngine::load,
             py::arg("race_hnfl"), py::arg("cont_hnfl"), py::arg("dcfn_path"))
        .def("set_canonical_1ply", &DirectCubefulEngine::set_canonical_1ply)
        .def("canonical_1ply", &DirectCubefulEngine::canonical_1ply)
        .def("set_bifurcation_policy", &DirectCubefulEngine::set_bifurcation_policy,
             py::arg("policy"), py::arg("margin") = 0.005f)
        .def("bifurcation_policy", &DirectCubefulEngine::bifurcation_policy)
        .def("clear_search_cache", &DirectCubefulEngine::clear_search_cache)
        .def("choose_move_1ply", [](const DirectCubefulEngine& eng, const std::vector<int>& board,
                                    int d1, int d2, int cube, const py::handle& owner,
                                    bool jacoby, bool beaver, int cap, int gammonless) {
            const auto b = list_to_board(board);
            const auto ci = make_direct_ci(eng, cube, parse_owner(owner), 0, 0, false,
                                           jacoby, beaver, cap, gammonless);
            const auto moves = eng.analyze_checker_1ply(b, d1, d2, ci, false, true);
            return moves.empty() ? b : moves.front().board;
        }, py::arg("board"), py::arg("d1"), py::arg("d2"), py::arg("cube"), py::arg("owner"),
           py::arg("jacoby"), py::arg("beaver"), py::arg("cap"), py::arg("gammonless") = 0)
        .def("cube_action", [](const DirectCubefulEngine& eng,
                               const py::handle& board_obj,
                               int cube_value,
                               const py::handle& cube_owner,
                               int away1,
                               int away2,
                               bool is_crawford,
                               bool jacoby,
                               bool beaver,
                               int max_cube_value,
                               int n_plies,
                               int n_threads,
                               py::object details,
                               int gammonless) {
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(cube_owner),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);
            if (n_plies <= 1) {
                return eng.evaluate_cube_1ply(b, ci, true);
            }
            const bool is_m = (away1 > 0 || away2 > 0);
            std::unique_ptr<DirectRollDetails> rolls;
            if (!details.is_none() && !dcfn_detail::exact_board_award(b)) {
                rolls = std::make_unique<DirectRollDetails>();
            }
            DirectCubeDecision cd;
            {
                py::gil_scoped_release release;
                cd = eng.analyze_cube_nply(b, ci, n_plies, true, n_threads, rolls.get());
            }
            if (rolls) {
                auto table = [&](int branch, float scale) {
                    py::list rows;
                    for (int r = 0; r < 21; ++r) {
                        const auto& roll = dcfn_detail::ROLLS_21[r];
                        const float v = rolls->value[branch][r];
                        py::dict row;
                        row["die1"] = roll.d2;
                        row["die2"] = roll.d1;
                        const auto post = board_to_list(rolls->board[branch][r]);
                        row["board"] = post;
                        row["checkers"] = post;
                        row["probs"] = rolls->probs[branch][r];
                        row["cubeful_equity"] = is_m ? mwc2eq(v, away1, away2, cube_value, is_crawford) : scale * v;
                        rows.append(row);
                    }
                    return rows;
                };
                details["nd"] = table(0, 1.0f);
                details["dt"] = can_double(ci)
                    ? table(cd.is_beaver && max_cube_value > 0 ? 2 : 1, cd.is_beaver ? 4.0f : 2.0f)
                    : py::list();
            }
            return cd;
        }, py::arg("board"), py::arg("cube_value") = 1, py::arg("cube_owner") = "centered",
           py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
           py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("max_cube_value") = 0,
           py::arg("n_plies") = 1, py::arg("n_threads") = 1, py::arg("details") = py::none(),
           py::arg("gammonless") = 0)
        .def("cube_action_fast", [](const DirectCubefulEngine& eng,
                                    const py::handle& board_obj,
                                    int cube_value,
                                    const py::handle& owner_obj,
                                    int away1,
                                    int away2,
                                    bool is_crawford,
                                    bool jacoby,
                                    bool beaver,
                                    int max_cube_value,
                                    int n_plies,
                                    int n_threads,
                                    int gammonless) {
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(owner_obj),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);
            DirectCubeDecision cd;
            if (n_plies <= 1) {
                cd = eng.evaluate_cube_1ply(b, ci, true);
            } else {
                py::gil_scoped_release release;
                cd = eng.analyze_cube_nply(b, ci, n_plies, true, n_threads);
            }
            float p78_buf[3 * 78];
            std::memcpy(p78_buf,       cd.outcomes_nd.p.data(),      78 * sizeof(float));
            std::memcpy(p78_buf + 78,  cd.outcomes_dt.p.data(),      78 * sizeof(float));
            std::memcpy(p78_buf + 156, cd.outcomes_optimal.p.data(), 78 * sizeof(float));
            const py::bytes p78 = make_bytes(p78_buf, sizeof(p78_buf));
            py::object probs_tup = py::none();
            if (cd.has_cubeless) {
                probs_tup = py::make_tuple(cd.probs[0], cd.probs[1], cd.probs[2], cd.probs[3], cd.probs[4]);
            }
            return py::make_tuple(
                cd.equity_nd, cd.equity_dt, cd.equity_dp, cd.optimal_equity,
                cd.should_double, cd.should_take, cd.is_beaver,
                probs_tup, cd.cubeless_equity, cd.has_cubeless,
                p78,
                cd.outcomes_nd.start_cube, static_cast<int>(cd.outcomes_nd.start_owner),
                cd.outcomes_dt.start_cube, static_cast<int>(cd.outcomes_dt.start_owner),
                cd.outcomes_optimal.start_cube, static_cast<int>(cd.outcomes_optimal.start_owner)
            );
        }, py::arg("board"), py::arg("cube_value"), py::arg("cube_owner"), py::arg("away1"),
           py::arg("away2"), py::arg("is_crawford"), py::arg("jacoby"), py::arg("beaver"),
           py::arg("max_cube_value"), py::arg("n_plies"), py::arg("n_threads"),
           py::arg("gammonless") = 0)
        .def("checker_play", [](const DirectCubefulEngine& eng,
                                const py::handle& board_obj,
                                int die1,
                                int die2,
                                int cube_value,
                                const py::handle& cube_owner,
                                int away1,
                                int away2,
                                bool is_crawford,
                                bool jacoby,
                                bool beaver,
                                int max_cube_value,
                                int n_plies,
                                int filter_max_moves,
                                float filter_threshold,
                                const py::object& force_boards_obj,
                                int n_threads,
                                int gammonless) {
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(cube_owner),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);
            std::vector<Board> fb_vec;
            if (!force_boards_obj.is_none()) {
                for (auto item : py::cast<py::sequence>(force_boards_obj)) {
                    fb_vec.push_back(list_to_board(py::cast<std::vector<int>>(item)));
                }
            }
            if (n_plies <= 1) {
                return eng.analyze_checker_1ply(b, die1, die2, ci, true);
            }
            py::gil_scoped_release release;
            return eng.analyze_checker_nply(
                b, die1, die2, ci, n_plies, filter_max_moves, filter_threshold, true,
                fb_vec.empty() ? nullptr : &fb_vec, n_threads);
        }, py::arg("board"), py::arg("die1"), py::arg("die2"),
           py::arg("cube_value") = 1, py::arg("cube_owner") = "centered",
           py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
           py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("max_cube_value") = 0,
           py::arg("n_plies") = 1, py::arg("filter_max_moves") = 5, py::arg("filter_threshold") = 0.08f,
           py::arg("force_boards") = py::none(), py::arg("n_threads") = 1,
           py::arg("gammonless") = 0)
        .def("checker_play_fast", [](const DirectCubefulEngine& eng,
                                     const py::handle& board_obj,
                                     int die1,
                                     int die2,
                                     int cube_value,
                                     const py::handle& owner_obj,
                                     int away1,
                                     int away2,
                                     bool is_crawford,
                                     bool jacoby,
                                     bool beaver,
                                     int max_cube_value,
                                     int n_plies,
                                     int filter_max_moves,
                                     float filter_threshold,
                                     const py::object& force_boards_obj,
                                     int n_threads,
                                     int gammonless) {
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(owner_obj),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);
            std::vector<Board> fb_vec;
            if (!force_boards_obj.is_none()) {
                for (auto item : py::cast<py::sequence>(force_boards_obj)) {
                    fb_vec.push_back(list_to_board(py::cast<std::vector<int>>(item)));
                }
            }
            std::vector<DirectMoveEval> mvs;
            if (n_plies <= 1) {
                mvs = eng.analyze_checker_1ply(b, die1, die2, ci, true);
            } else {
                py::gil_scoped_release release;
                mvs = eng.analyze_checker_nply(
                    b, die1, die2, ci, n_plies, filter_max_moves, filter_threshold, true,
                    fb_vec.empty() ? nullptr : &fb_vec, n_threads);
            }
            const size_t nm = mvs.size();
            const py::bytes p78 = make_uninitialized_bytes(nm * 78u * sizeof(float));
            float* p78_ptr = reinterpret_cast<float*>(PyBytes_AS_STRING(p78.ptr()));
            py::list rows(nm);
            for (size_t i = 0; i < nm; ++i) {
                const auto& mv = mvs[i];
                std::memcpy(p78_ptr + i * 78u, mv.outcomes.p.data(), 78 * sizeof(float));
                py::object probs_tup = py::none();
                if (mv.has_cubeless) {
                    probs_tup = py::make_tuple(mv.probs[0], mv.probs[1], mv.probs[2], mv.probs[3], mv.probs[4]);
                }
                PyList_SET_ITEM(rows.ptr(), static_cast<py::ssize_t>(i),
                    py::make_tuple(
                        make_board_list(mv.board), mv.equity, mv.equity_diff, static_cast<int>(mv.eval_ply),
                        probs_tup, mv.cubeless_equity, mv.has_cubeless,
                        mv.outcomes.start_cube, static_cast<int>(mv.outcomes.start_owner)
                    ).release().ptr());
            }
            return py::make_tuple(rows, p78);
        }, py::arg("board"), py::arg("die1"), py::arg("die2"), py::arg("cube_value"),
           py::arg("cube_owner"), py::arg("away1"), py::arg("away2"), py::arg("is_crawford"),
           py::arg("jacoby"), py::arg("beaver"), py::arg("max_cube_value"), py::arg("n_plies"),
           py::arg("filter_max_moves"), py::arg("filter_threshold"), py::arg("force_boards"),
           py::arg("n_threads"), py::arg("gammonless") = 0)
        .def("materialize_v6_cube_outcomes", [](const DirectCubefulEngine& eng, const py::bytes& pack_bytes) {
            const std::string_view bytes = bytes_view(pack_bytes);
            if (bytes.size() != sizeof(CubePack) || bytes[0] != 1) throw py::value_error("Not a lazy cube pack");
            CubePack pack{};
            std::memcpy(&pack, bytes.data(), sizeof(pack));
            check_pack_position(eng, pack.roller_ci, pack.sum.spec_id);
            CubefulOutcomes ond{}, odt{}, oop{};
            eng.materialize_v6_cube_outcomes(pack, ond, odt, oop);
            float p78_buf[3 * 78];
            std::memcpy(p78_buf,       ond.p.data(), 78 * sizeof(float));
            std::memcpy(p78_buf + 78,  odt.p.data(), 78 * sizeof(float));
            std::memcpy(p78_buf + 156, oop.p.data(), 78 * sizeof(float));
            const py::bytes p78 = make_bytes(p78_buf, sizeof(p78_buf));
            return py::make_tuple(
                p78,
                ond.start_cube, static_cast<int>(ond.start_owner),
                odt.start_cube, static_cast<int>(odt.start_owner),
                oop.start_cube, static_cast<int>(oop.start_owner)
            );
        })
        .def("materialize_v6_move_outcome", [](const DirectCubefulEngine& eng, const py::bytes& pack_bytes, int idx) {
            const std::string_view pack = bytes_view(pack_bytes);
            if (check_move_pack(pack, idx) != 1) throw py::value_error("Not a lazy move pack");
            MoveHeader hdr{};
            MoveItem item{};
            std::memcpy(&hdr, pack.data(), sizeof(hdr));
            std::memcpy(&item, pack.data() + sizeof(hdr) + static_cast<size_t>(idx) * sizeof(item), sizeof(item));
            check_pack_position(eng, hdr.opp_ci, item.sum.spec_id);
            const CubefulOutcomes mo = eng.materialize_v6_move_outcome(hdr, item);
            const py::bytes p78 = make_bytes(mo.p.data(), 78 * sizeof(float));
            return py::make_tuple(p78, mo.start_cube, static_cast<int>(mo.start_owner));
        })
        .def("unpack_v6_move_probs5", [](const DirectCubefulEngine& /*eng*/, const py::bytes& pack_bytes, int idx) {
            const std::string_view pack = bytes_view(pack_bytes);
            const size_t i = static_cast<size_t>(idx);
            size_t off = 0;
            if (check_move_pack(pack, idx) == 1) {
                off = sizeof(MoveHeader) + i * sizeof(MoveItem) + offsetof(MoveItem, probs5);
            } else {
                uint32_t n_moves = 0;
                std::memcpy(&n_moves, pack.data() + 4, sizeof(n_moves));
                off = PACK0_HEADER + n_moves * PACK0_PROBS78 + i * PACK0_PROBS5;
            }
            float p5[5]{};
            std::memcpy(p5, pack.data() + off, sizeof(p5));
            return py::make_tuple(p5[0], p5[1], p5[2], p5[3], p5[4]);
        })
        .def("bgbot_cube_action_fast", [](py::object eng_self,
                                          const py::handle& board_obj,
                                          int cube_value,
                                          const py::handle& owner_obj,
                                          int away1,
                                          int away2,
                                          bool is_crawford,
                                          bool jacoby,
                                          bool beaver,
                                          int max_cube_value,
                                          int n_plies,
                                          int n_threads,
                                          const py::handle& level_lbl_obj,
                                          const py::handle& fast_cube_cls,
                                          int gammonless) {
            const auto& eng = py::cast<const DirectCubefulEngine&>(eng_self);
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(owner_obj),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);

            static PyObject* const s_nd_act = interned("No Double");
            static PyObject* const s_dt_act = interned("Double/Take");
            static PyObject* const s_dp_act = interned("Double/Pass");
            static PyObject* const s_db_act = interned("Double/Beaver");

            DirectCubeDecision cd{};
            py::bytes pack_py;
            DirectCubefulEngine::V6LazyCubePack lazy_pack{};
            if (n_plies <= 1 && eng.eval_cube_1ply_v6_lazy(b, ci, cd, lazy_pack)) {
                pack_py = make_bytes(&lazy_pack, sizeof(lazy_pack));
            } else {
                if (n_plies <= 1) {
                    cd = eng.evaluate_cube_1ply(b, ci, true);
                } else {
                    py::gil_scoped_release release;
                    cd = eng.analyze_cube_nply(b, ci, n_plies, true, n_threads);
                }
                struct Mode0CubePack {
                    uint8_t mode;
                    uint8_t has_cl;
                    uint8_t pad[2];
                    float probs5[5];
                    float p78[3 * 78];
                    int32_t sc_so[6];
                } m0{};
                m0.mode = 0;
                m0.has_cl = cd.has_cubeless ? 1u : 0u;
                for (int k = 0; k < 5; ++k) m0.probs5[k] = cd.probs[k];
                std::memcpy(m0.p78,       cd.outcomes_nd.p.data(),      78 * sizeof(float));
                std::memcpy(m0.p78 + 78,  cd.outcomes_dt.p.data(),      78 * sizeof(float));
                std::memcpy(m0.p78 + 156, cd.outcomes_optimal.p.data(), 78 * sizeof(float));
                m0.sc_so[0] = cd.outcomes_nd.start_cube;
                m0.sc_so[1] = cd.outcomes_nd.start_owner;
                m0.sc_so[2] = cd.outcomes_dt.start_cube;
                m0.sc_so[3] = cd.outcomes_dt.start_owner;
                m0.sc_so[4] = cd.outcomes_optimal.start_cube;
                m0.sc_so[5] = cd.outcomes_optimal.start_owner;
                pack_py = make_bytes(&m0, sizeof(m0));
            }

            const py::object cleq_o = cd.has_cubeless ? make_float(cd.cubeless_equity) : py::none();
            const py::object nd_o  = make_float(cd.equity_nd);
            const py::object dt_o  = make_float(cd.equity_dt);
            const py::object dp_o  = make_float(cd.equity_dp);
            const py::object opt_o = make_float(cd.optimal_equity);
            PyObject* act_s = !cd.should_double ? s_nd_act : (!cd.should_take ? s_dp_act : (cd.is_beaver ? s_db_act : s_dt_act));

            PyObject* r_args[11] = {
                cleq_o.ptr(), nd_o.ptr(), dt_o.ptr(), dp_o.ptr(),
                cd.should_double ? Py_True : Py_False,
                cd.should_take ? Py_True : Py_False,
                opt_o.ptr(), act_s, level_lbl_obj.ptr(),
                cd.is_beaver ? Py_True : Py_False,
                pack_py.ptr()
            };
            return checked(PyObject_Vectorcall(fast_cube_cls.ptr(), r_args, 11, nullptr));
        }, py::arg("board"), py::arg("cube_value"), py::arg("cube_owner"), py::arg("away1"),
           py::arg("away2"), py::arg("is_crawford"), py::arg("jacoby"), py::arg("beaver"),
           py::arg("max_cube_value"), py::arg("n_plies"), py::arg("n_threads"),
           py::arg("level_lbl"), py::arg("fast_cube_cls"), py::arg("gammonless") = 0)
        .def("bgbot_checker_play_fast", [](py::object eng_self,
                                           const py::handle& board_obj,
                                           int die1,
                                           int die2,
                                           int cube_value,
                                           const py::handle& owner_obj,
                                           int away1,
                                           int away2,
                                           bool is_crawford,
                                           bool jacoby,
                                           bool beaver,
                                           int max_cube_value,
                                           int n_plies,
                                           int filter_max_moves,
                                           float filter_threshold,
                                           const py::object& force_boards_obj,
                                           int n_threads,
                                           const py::handle& def_lvl_obj,
                                           const py::handle& chk_res_cls,
                                           const py::handle& fast_move_cls,
                                           int gammonless) {
            const auto& eng = py::cast<const DirectCubefulEngine&>(eng_self);
            const bool board_is_list = PyList_CheckExact(board_obj.ptr()) && PyList_GET_SIZE(board_obj.ptr()) == 26;
            const Board b = parse_board_handle(board_obj);
            const CubeInfo ci = make_direct_ci(eng, cube_value, parse_owner(owner_obj),
                                               away1, away2, is_crawford, jacoby, beaver,
                                               max_cube_value, gammonless);

            static PyObject* const s_lvls[7] = {
                interned("Rollout"),
                interned("1-ply"),
                interned("2-ply"),
                interned("3-ply"),
                interned("4-ply"),
                interned("5-ply"),
                interned("6-ply"),
            };

            std::vector<DirectMoveEval> mvs;
            py::bytes pack_py;

            if (n_plies <= 1) {
                std::vector<DirectCubefulEngine::V6LazyMoveItem> lazy_items;
                DirectCubefulEngine::V6LazyMoveHeader hdr{};
                eng.eval_checker_1ply_v6_lazy(b, die1, die2, ci, mvs, lazy_items, hdr);
                const size_t nm = mvs.size();
                const size_t tot_bytes = sizeof(hdr) + nm * sizeof(DirectCubefulEngine::V6LazyMoveItem);
                pack_py = make_uninitialized_bytes(tot_bytes);
                char* dst = PyBytes_AS_STRING(pack_py.ptr());
                std::memcpy(dst, &hdr, sizeof(hdr));
                if (nm > 0) {
                    std::memcpy(dst + sizeof(hdr), lazy_items.data(), nm * sizeof(DirectCubefulEngine::V6LazyMoveItem));
                }
            } else {
                std::vector<Board> fb_vec;
                if (!force_boards_obj.is_none()) {
                    for (auto item : py::cast<py::sequence>(force_boards_obj)) {
                        fb_vec.push_back(list_to_board(py::cast<std::vector<int>>(item)));
                    }
                }
                {
                    py::gil_scoped_release release;
                    mvs = eng.analyze_checker_nply(
                        b, die1, die2, ci, n_plies, filter_max_moves, filter_threshold, true,
                        fb_vec.empty() ? nullptr : &fb_vec, n_threads);
                }
                const uint32_t nm = static_cast<uint32_t>(mvs.size());
                const uint8_t has_cl = (!mvs.empty() && mvs[0].has_cubeless) ? 1u : 0u;
                const size_t p78_bytes = nm * PACK0_PROBS78;
                const size_t prb_bytes = nm * PACK0_PROBS5;
                const size_t meta_bytes = nm * PACK0_START;
                pack_py = make_uninitialized_bytes(PACK0_HEADER + p78_bytes + prb_bytes + meta_bytes);
                char* dst = PyBytes_AS_STRING(pack_py.ptr());
                dst[0] = 0;
                dst[1] = static_cast<char>(has_cl);
                dst[2] = 0;
                dst[3] = 0;
                std::memcpy(dst + 4, &nm, sizeof(uint32_t));
                float* p78_p = reinterpret_cast<float*>(dst + PACK0_HEADER);
                float* prb_p = reinterpret_cast<float*>(dst + PACK0_HEADER + p78_bytes);
                int32_t* sc_p = reinterpret_cast<int32_t*>(dst + PACK0_HEADER + p78_bytes + prb_bytes);
                for (uint32_t i = 0; i < nm; ++i) {
                    const auto& mv = mvs[i];
                    std::memcpy(p78_p + static_cast<size_t>(i) * 78u, mv.outcomes.p.data(), 78 * sizeof(float));
                    for (int k = 0; k < 5; ++k) prb_p[static_cast<size_t>(i) * 5u + k] = mv.probs[k];
                    sc_p[static_cast<size_t>(i) * 2u] = mv.outcomes.start_cube;
                    sc_p[static_cast<size_t>(i) * 2u + 1] = mv.outcomes.start_owner;
                }
            }

            const size_t nm = mvs.size();
            const py::object mv_list = checked(PyList_New(static_cast<Py_ssize_t>(nm)));
            PyObject* first_lvl = def_lvl_obj.ptr();

            for (size_t i = 0; i < nm; ++i) {
                const auto& mv = mvs[i];
                const int ep = static_cast<int>(mv.eval_ply);
                PyObject* lv_s = (ep >= 0 && ep < 7) ? s_lvls[ep] : def_lvl_obj.ptr();
                if (i == 0) first_lvl = lv_s;

                const py::object blst   = make_board_list(mv.board);
                const py::object eq_o   = make_float(mv.equity);
                const py::object cleq_o = mv.has_cubeless ? make_float(mv.cubeless_equity) : py::none();
                const py::object diff_o = make_float(mv.equity_diff);
                const py::object idx_o  = make_int(static_cast<int>(i));

                PyObject* m_args[7] = {blst.ptr(), eq_o.ptr(), cleq_o.ptr(), diff_o.ptr(),
                                       lv_s, pack_py.ptr(), idx_o.ptr()};
                py::object mo = checked(PyObject_Vectorcall(fast_move_cls.ptr(), m_args, 7, nullptr));
                PyList_SET_ITEM(mv_list.ptr(), static_cast<Py_ssize_t>(i), mo.release().ptr());
            }

            const py::object brd_arg = board_is_list ? py::reinterpret_borrow<py::object>(board_obj)
                                                     : make_board_list(b);
            const py::object d1_o = make_int(die1);
            const py::object d2_o = make_int(die2);
            PyObject* r_args[5] = {mv_list.ptr(), brd_arg.ptr(), d1_o.ptr(), d2_o.ptr(), first_lvl};
            return checked(PyObject_Vectorcall(chk_res_cls.ptr(), r_args, 5, nullptr));
        }, py::arg("board"), py::arg("die1"), py::arg("die2"), py::arg("cube_value"),
           py::arg("cube_owner"), py::arg("away1"), py::arg("away2"), py::arg("is_crawford"),
           py::arg("jacoby"), py::arg("beaver"), py::arg("max_cube_value"), py::arg("n_plies"),
           py::arg("filter_max_moves"), py::arg("filter_threshold"), py::arg("force_boards"),
           py::arg("n_threads"), py::arg("def_lvl"), py::arg("chk_res_cls"),
           py::arg("fast_move_cls"), py::arg("gammonless") = 0)
        .def("batch_cube_action", [](const DirectCubefulEngine& eng,
                                     const py::list& positions,
                                     int n_plies,
                                     int n_threads,
                                     bool jacoby,
                                     bool beaver,
                                     int max_cube_value,
                                     bool with_outcomes) {
            struct Req { Board b; CubeInfo ci; };
            const size_t n = py::len(positions);
            std::vector<Req> reqs(n);
            for (size_t i = 0; i < n; ++i) {
                py::dict d = py::cast<py::dict>(positions[i]);
                reqs[i].b = list_to_board(py::cast<std::vector<int>>(d["board"]));
                reqs[i].ci = parse_dict_ci(eng, d, jacoby, beaver, max_cube_value);
            }
            std::vector<DirectCubeDecision> res(n);
            {
                py::gil_scoped_release release;
                const int hw_t = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
                const int req_t = (n_threads <= 0) ? hw_t : n_threads;
                const int nw = std::max(1, std::min(static_cast<int>(std::max<size_t>(1, n)), req_t));
                const bool use_v6_chunk = (n_plies <= 1);
                const size_t chunk_sz = use_v6_chunk ? 24 : ((n_plies >= 3) ? 1 : 2);
                if (nw <= 1) {
                    if (use_v6_chunk) {
                        for (size_t i = 0; i < n; i += chunk_sz) {
                            eng.eval_cube_1ply_chunk_v6(&reqs[i], std::min(chunk_sz, n - i), with_outcomes, &res[i]);
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            res[i] = eng.analyze_cube_nply(reqs[i].b, reqs[i].ci, n_plies, with_outcomes, req_t);
                        }
                    }
                } else {
                    const int n_chunks = static_cast<int>((n + chunk_sz - 1) / chunk_sz);
                    std::atomic<size_t> cursor{0};
                    multipy_parallel_run(std::min(nw, std::max(1, n_chunks)), [&]() {
                        while (true) {
                            const size_t i = cursor.fetch_add(chunk_sz, std::memory_order_relaxed);
                            if (i >= n) break;
                            const size_t end = std::min(n, i + chunk_sz);
                            if (use_v6_chunk) {
                                eng.eval_cube_1ply_chunk_v6(&reqs[i], end - i, with_outcomes, &res[i]);
                            } else {
                                for (size_t k = i; k < end; ++k) {
                                    res[k] = eng.analyze_cube_nply(reqs[k].b, reqs[k].ci, n_plies, with_outcomes, 1);
                                }
                            }
                        }
                    });
                }
            }
            return res;
        }, py::arg("positions"), py::arg("n_plies") = 1, py::arg("n_threads") = 0,
           py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("max_cube_value") = 0,
           py::arg("with_outcomes") = true)
        .def("batch_checker_play", [](const DirectCubefulEngine& eng,
                                      const py::list& positions,
                                      int n_plies,
                                      int n_threads,
                                      bool jacoby,
                                      bool beaver,
                                      int max_cube_value,
                                      int filter_max_moves,
                                      float filter_threshold,
                                      bool with_outcomes) {
            struct Req { Board b; int d1; int d2; CubeInfo ci; };
            const size_t n = py::len(positions);
            std::vector<Req> reqs(n);
            for (size_t i = 0; i < n; ++i) {
                py::dict d = py::cast<py::dict>(positions[i]);
                reqs[i].b = list_to_board(py::cast<std::vector<int>>(d["board"]));
                reqs[i].d1 = py::cast<int>(d["die1"]);
                reqs[i].d2 = py::cast<int>(d["die2"]);
                reqs[i].ci = parse_dict_ci(eng, d, jacoby, beaver, max_cube_value);
            }
            std::vector<std::vector<DirectMoveEval>> res(n);
            {
                py::gil_scoped_release release;
                const int hw_t = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
                const int req_t = (n_threads <= 0) ? hw_t : n_threads;
                const int nw = std::max(1, std::min(static_cast<int>(std::max<size_t>(1, n)), req_t));
                const bool use_v6_chunk = (n_plies <= 1);
                const size_t chunk_sz = use_v6_chunk ? 16 : ((n_plies >= 3) ? 1 : 2);
                if (nw <= 1) {
                    if (use_v6_chunk) {
                        for (size_t i = 0; i < n; i += chunk_sz) {
                            eng.eval_checker_1ply_chunk_v6(&reqs[i], std::min(chunk_sz, n - i), with_outcomes, &res[i]);
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            res[i] = eng.analyze_checker_nply(
                                reqs[i].b, reqs[i].d1, reqs[i].d2, reqs[i].ci,
                                n_plies, filter_max_moves, filter_threshold, with_outcomes, nullptr, req_t);
                        }
                    }
                } else {
                    const int n_chunks = static_cast<int>((n + chunk_sz - 1) / chunk_sz);
                    std::atomic<size_t> cursor{0};
                    multipy_parallel_run(std::min(nw, std::max(1, n_chunks)), [&]() {
                        while (true) {
                            const size_t i = cursor.fetch_add(chunk_sz, std::memory_order_relaxed);
                            if (i >= n) break;
                            const size_t end = std::min(n, i + chunk_sz);
                            if (use_v6_chunk) {
                                eng.eval_checker_1ply_chunk_v6(&reqs[i], end - i, with_outcomes, &res[i]);
                            } else {
                                for (size_t k = i; k < end; ++k) {
                                    res[k] = eng.analyze_checker_nply(
                                        reqs[k].b, reqs[k].d1, reqs[k].d2, reqs[k].ci,
                                        n_plies, filter_max_moves, filter_threshold, with_outcomes, nullptr, 1);
                                }
                            }
                        }
                    });
                }
            }
            return res;
        }, py::arg("positions"), py::arg("n_plies") = 1, py::arg("n_threads") = 0,
           py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("max_cube_value") = 0,
           py::arg("filter_max_moves") = 5, py::arg("filter_threshold") = 0.08f,
           py::arg("with_outcomes") = true)
        .def("batch_checker_play_arrays", [](const DirectCubefulEngine& eng,
                                             const py::list& positions,
                                             int n_plies,
                                             int n_threads,
                                             bool jacoby,
                                             bool beaver,
                                             int max_cube_value,
                                             int filter_max_moves,
                                             float filter_threshold,
                                             bool with_outcomes) {
            struct Req { Board b; int d1; int d2; CubeInfo ci; };
            const size_t n = py::len(positions);
            std::vector<Req> reqs(n);
            for (size_t i = 0; i < n; ++i) {
                py::dict d = py::cast<py::dict>(positions[i]);
                reqs[i].b = list_to_board(py::cast<std::vector<int>>(d["board"]));
                reqs[i].d1 = py::cast<int>(d["die1"]);
                reqs[i].d2 = py::cast<int>(d["die2"]);
                reqs[i].ci = parse_dict_ci(eng, d, jacoby, beaver, max_cube_value);
            }
            std::vector<std::vector<DirectMoveEval>> res(n);
            {
                py::gil_scoped_release release;
                const int hw_t = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
                const int req_t = (n_threads <= 0) ? hw_t : n_threads;
                const int nw = std::max(1, std::min(static_cast<int>(std::max<size_t>(1, n)), req_t));
                const bool use_v6_chunk = (n_plies <= 1);
                const size_t chunk_sz = use_v6_chunk ? 16 : ((n_plies >= 3) ? 1 : 2);
                if (nw <= 1) {
                    if (use_v6_chunk) {
                        for (size_t i = 0; i < n; i += chunk_sz) {
                            eng.eval_checker_1ply_chunk_v6(&reqs[i], std::min(chunk_sz, n - i), with_outcomes, &res[i]);
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            res[i] = eng.analyze_checker_nply(
                                reqs[i].b, reqs[i].d1, reqs[i].d2, reqs[i].ci,
                                n_plies, filter_max_moves, filter_threshold, with_outcomes, nullptr, req_t);
                        }
                    }
                } else {
                    const int n_chunks = static_cast<int>((n + chunk_sz - 1) / chunk_sz);
                    std::atomic<size_t> cursor{0};
                    multipy_parallel_run(std::min(nw, std::max(1, n_chunks)), [&]() {
                        while (true) {
                            const size_t i = cursor.fetch_add(chunk_sz, std::memory_order_relaxed);
                            if (i >= n) break;
                            const size_t end = std::min(n, i + chunk_sz);
                            if (use_v6_chunk) {
                                eng.eval_checker_1ply_chunk_v6(&reqs[i], end - i, with_outcomes, &res[i]);
                            } else {
                                for (size_t k = i; k < end; ++k) {
                                    res[k] = eng.analyze_checker_nply(
                                        reqs[k].b, reqs[k].d1, reqs[k].d2, reqs[k].ci,
                                        n_plies, filter_max_moves, filter_threshold, with_outcomes, nullptr, 1);
                                }
                            }
                        }
                    });
                }
            }

            size_t tot_m = 0;
            for (size_t i = 0; i < n; ++i) tot_m += res[i].size();
            const bool has_cl = with_outcomes && eng.has_cubeless_head();

            py::array_t<int32_t> offs_arr(static_cast<py::ssize_t>(n + 1));
            py::array_t<int8_t> boards_arr({static_cast<py::ssize_t>(tot_m), py::ssize_t(26)});
            py::array_t<float> eq_arr(static_cast<py::ssize_t>(tot_m));
            py::array_t<float> diff_arr(static_cast<py::ssize_t>(tot_m));
            py::array_t<int8_t> ply_arr(static_cast<py::ssize_t>(tot_m));
            py::array_t<float> cl_eq_arr(static_cast<py::ssize_t>(has_cl ? tot_m : 0));
            py::array_t<float> probs_arr({static_cast<py::ssize_t>(has_cl ? tot_m : 0), py::ssize_t(5)});
            py::array_t<float> p78_arr({static_cast<py::ssize_t>(with_outcomes ? tot_m : 0), py::ssize_t(78)});
            py::array_t<int32_t> sc_arr(static_cast<py::ssize_t>(with_outcomes ? tot_m : 0));
            py::array_t<int8_t> so_arr(static_cast<py::ssize_t>(with_outcomes ? tot_m : 0));

            int32_t* op = offs_arr.mutable_data();
            int8_t* bp = boards_arr.mutable_data();
            float* eqp = eq_arr.mutable_data();
            float* dfp = diff_arr.mutable_data();
            int8_t* plp = ply_arr.mutable_data();
            float* clep = has_cl ? cl_eq_arr.mutable_data() : nullptr;
            float* prp = has_cl ? probs_arr.mutable_data() : nullptr;
            float* p78p = with_outcomes ? p78_arr.mutable_data() : nullptr;
            int32_t* scp = with_outcomes ? sc_arr.mutable_data() : nullptr;
            int8_t* sop = with_outcomes ? so_arr.mutable_data() : nullptr;

            {
                py::gil_scoped_release release;
                op[0] = 0;
                size_t cur = 0;
                for (size_t i = 0; i < n; ++i) {
                    const auto& mvs = res[i];
                    op[i + 1] = static_cast<int32_t>(cur + mvs.size());
                    for (const auto& mv : mvs) {
                        for (int k = 0; k < 26; ++k) bp[cur * 26u + k] = static_cast<int8_t>(mv.board[k]);
                        eqp[cur] = mv.equity;
                        dfp[cur] = mv.equity_diff;
                        plp[cur] = static_cast<int8_t>(mv.eval_ply);
                        if (has_cl) {
                            clep[cur] = mv.cubeless_equity;
                            const float w = mv.probs[0];
                            const float gw = std::min(mv.probs[1], w);
                            const float bw = std::min(mv.probs[2], gw);
                            const float loss = 1.0f - w;
                            const float gl = std::min(mv.probs[3], loss);
                            const float bl = std::min(mv.probs[4], gl);
                            prp[cur * 5u + 0] = w;
                            prp[cur * 5u + 1] = gw;
                            prp[cur * 5u + 2] = bw;
                            prp[cur * 5u + 3] = gl;
                            prp[cur * 5u + 4] = bl;
                        }
                        if (with_outcomes) {
                            std::memcpy(p78p + cur * 78u, mv.outcomes.p.data(), 78u * sizeof(float));
                            scp[cur] = mv.outcomes.start_cube;
                            sop[cur] = mv.outcomes.start_owner;
                        }
                        ++cur;
                    }
                }
            }
            return py::make_tuple(offs_arr, boards_arr, eq_arr, diff_arr, ply_arr, has_cl, cl_eq_arr, probs_arr, p78_arr, sc_arr, so_arr);
        }, py::arg("positions"), py::arg("n_plies") = 1, py::arg("n_threads") = 0,
           py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("max_cube_value") = 0,
           py::arg("filter_max_moves") = 5, py::arg("filter_threshold") = 0.08f,
           py::arg("with_outcomes") = true)
        .def("record_paths", [](const DirectCubefulEngine& eng, const std::vector<int>& checkers,
                                int cv, const py::handle& owner, int a1, int a2, bool crawford, bool jacoby,
                                bool beaver, int cap, int basis, int trials, uint32_t seed, int threads,
                                int checker, int late, int threshold, int cube, int cube_late, int leaf,
                                const py::object& progress, int gammonless) {
            const Board board = list_to_board(checkers);
            const CubeInfo ci = make_direct_ci(eng, cv, parse_owner(owner), a1, a2, crawford, jacoby, beaver, cap,
                                               gammonless);
            ProgressBridge bridge(progress, [&eng]() { eng.cancel(); });
            DirectCubefulEngine::RolloutHooks hooks;
            hooks.progress = bridge.callback();
            RolloutStrategy::RecordedPaths paths;
            {
                py::gil_scoped_release release;
                paths = eng.record_paths(board, ci, basis, trials, seed, threads, checker, late,
                                         threshold, cube, cube_late, leaf, hooks);
            }
            if (bridge.failed()) {
                eng.reset_cancel();
                bridge.rethrow_if_failed();
            }
            if (eng.is_cancelled()) throw RolloutCancelled();
            return recorded_paths_to_dict(paths);
        }, py::arg("board"), py::arg("cube_value"), py::arg("cube_owner"), py::arg("away1"),
           py::arg("away2"), py::arg("is_crawford"), py::arg("jacoby"), py::arg("beaver"),
           py::arg("max_cube_value"), py::arg("basis_cube"), py::arg("n_trials"), py::arg("seed"),
           py::arg("n_threads"), py::arg("decision_ply"), py::arg("late_ply"), py::arg("late_threshold"),
           py::arg("cube_ply"), py::arg("cube_late_ply"), py::arg("truncation_ply"),
           py::arg("progress") = py::none(), py::arg("gammonless") = 0)
        .def("batch_rollout_cube", [](const DirectCubefulEngine& eng,
                                      const py::list& positions,
                                      int level_code,
                                      int n_trials_override,
                                      int n_threads,
                                      bool jacoby,
                                      bool beaver,
                                      uint32_t seed,
                                      int max_cube_value,
                                      int truncation_depth,
                                      int decision_ply,
                                      int late_ply,
                                      int late_threshold,
                                      int truncation_ply,
                                      int cube_ply,
                                      int cube_late_ply,
                                      const py::object& progress,
                                      double target_se,
                                      int max_batches) {
            struct Req { Board b; CubeInfo ci; };
            const size_t n = py::len(positions);
            std::vector<Req> reqs(n);
            for (size_t i = 0; i < n; ++i) {
                py::dict d = py::cast<py::dict>(positions[i]);
                reqs[i].b = list_to_board(py::cast<std::vector<int>>(d["board"]));
                reqs[i].ci = parse_dict_ci(eng, d, jacoby, beaver, max_cube_value);
            }
            std::vector<DirectCubeDecision> res(n);
            ProgressBridge bridge(progress, [&eng]() { eng.cancel(); });
            DirectCubefulEngine::RolloutHooks hooks;
            hooks.progress = bridge.callback();
            {
                py::gil_scoped_release release;
                const int tot_t = n_threads > 0 ? n_threads
                    : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
                if (n == 1) {
                    res[0] = eng.analyze_cube_rollout(
                        reqs[0].b, reqs[0].ci, level_code, n_trials_override, seed, tot_t,
                        truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                        cube_ply, cube_late_ply, hooks.progress ? &hooks : nullptr,
                        target_se, max_batches);
                } else if (n > 1) {
                    const int nw = std::max(1, std::min(static_cast<int>(n), tot_t));
                    const int inner_t = std::max(1, tot_t / nw);
                    std::atomic<size_t> cursor{0};
                    if (nw <= 1) {
                        for (size_t i = 0; i < n; ++i) {
                            res[i] = eng.analyze_cube_rollout(
                                reqs[i].b, reqs[i].ci, level_code, n_trials_override, seed, inner_t,
                                truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                                cube_ply, cube_late_ply, nullptr, target_se, max_batches);
                        }
                    } else {
                        multipy_parallel_run(nw, [&]() {
                            while (true) {
                                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                                if (i >= n) break;
                                res[i] = eng.analyze_cube_rollout(
                                    reqs[i].b, reqs[i].ci, level_code, n_trials_override, seed, inner_t,
                                    truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                                    cube_ply, cube_late_ply, nullptr, target_se, max_batches);
                            }
                        });
                    }
                }
            }
            if (bridge.failed()) {
                eng.reset_cancel();
                bridge.rethrow_if_failed();
            }
            if (eng.is_cancelled()) throw RolloutCancelled();
            return res;
        }, py::arg("positions"), py::arg("level_code") = 1, py::arg("n_trials_override") = 0,
           py::arg("n_threads") = 0, py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("seed") = 42,
           py::arg("max_cube_value") = 0, py::arg("truncation_depth") = -1, py::arg("decision_ply") = -1,
           py::arg("late_ply") = -1, py::arg("late_threshold") = -1, py::arg("truncation_ply") = -1,
           py::arg("cube_ply") = -1, py::arg("cube_late_ply") = -1,
           py::arg("progress") = py::none(),
           py::arg("target_se") = 0.0, py::arg("max_batches") = 1)
        .def("batch_rollout_checker", [](const DirectCubefulEngine& eng,
                                         const py::list& positions,
                                         int level_code,
                                         int n_trials_override,
                                         int n_threads,
                                         bool jacoby,
                                         bool beaver,
                                         uint32_t seed,
                                         int max_cube_value,
                                         int filter_max_moves,
                                         float filter_threshold,
                                         int truncation_depth,
                                         int decision_ply,
                                         int late_ply,
                                         int late_threshold,
                                         int truncation_ply,
                                         int cube_ply,
                                         int cube_late_ply,
                                         const py::object& force_boards_obj,
                                         const py::object& progress,
                                         double target_se,
                                         int max_batches) {
            struct Req { Board b; int d1; int d2; CubeInfo ci; };
            const size_t n = py::len(positions);
            std::vector<Req> reqs(n);
            for (size_t i = 0; i < n; ++i) {
                py::dict d = py::cast<py::dict>(positions[i]);
                reqs[i].b = list_to_board(py::cast<std::vector<int>>(d["board"]));
                reqs[i].d1 = py::cast<int>(d["die1"]);
                reqs[i].d2 = py::cast<int>(d["die2"]);
                reqs[i].ci = parse_dict_ci(eng, d, jacoby, beaver, max_cube_value);
            }
            std::vector<Board> fb_vec;
            if (!force_boards_obj.is_none()) {
                for (auto item : py::cast<py::sequence>(force_boards_obj)) {
                    fb_vec.push_back(list_to_board(py::cast<std::vector<int>>(item)));
                }
            }
            std::vector<std::vector<DirectMoveEval>> res(n);
            ProgressBridge bridge(progress, [&eng]() { eng.cancel(); });
            DirectCubefulEngine::RolloutHooks hooks;
            hooks.progress = bridge.callback();
            {
                py::gil_scoped_release release;
                const int tot_t = n_threads > 0 ? n_threads
                    : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
                if (n == 1) {
                    res[0] = eng.evaluate_checker_rollout(
                        reqs[0].b, reqs[0].d1, reqs[0].d2, reqs[0].ci, level_code, n_trials_override, seed,
                        filter_max_moves, filter_threshold, tot_t,
                        truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                        cube_ply, cube_late_ply,
                        fb_vec.empty() ? nullptr : &fb_vec,
                        hooks.progress ? &hooks : nullptr, target_se, max_batches);
                } else if (n > 1) {
                    const int nw = std::max(1, std::min(static_cast<int>(n), tot_t));
                    const int inner_t = std::max(1, tot_t / nw);
                    std::atomic<size_t> cursor{0};
                    if (nw <= 1) {
                        for (size_t i = 0; i < n; ++i) {
                            res[i] = eng.evaluate_checker_rollout(
                                reqs[i].b, reqs[i].d1, reqs[i].d2, reqs[i].ci, level_code, n_trials_override, seed,
                                filter_max_moves, filter_threshold, inner_t,
                                truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                                cube_ply, cube_late_ply,
                                fb_vec.empty() ? nullptr : &fb_vec, nullptr, target_se, max_batches);
                        }
                    } else {
                        multipy_parallel_run(nw, [&]() {
                            while (true) {
                                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                                if (i >= n) break;
                                res[i] = eng.evaluate_checker_rollout(
                                    reqs[i].b, reqs[i].d1, reqs[i].d2, reqs[i].ci, level_code, n_trials_override, seed,
                                    filter_max_moves, filter_threshold, inner_t,
                                    truncation_depth, decision_ply, late_ply, late_threshold, truncation_ply,
                                    cube_ply, cube_late_ply,
                                    fb_vec.empty() ? nullptr : &fb_vec, nullptr, target_se, max_batches);
                            }
                        });
                    }
                }
            }
            if (bridge.failed()) {
                eng.reset_cancel();
                bridge.rethrow_if_failed();
            }
            if (eng.is_cancelled()) throw RolloutCancelled();
            return res;
        }, py::arg("positions"), py::arg("level_code") = 1, py::arg("n_trials_override") = 0,
           py::arg("n_threads") = 0, py::arg("jacoby") = true, py::arg("beaver") = true, py::arg("seed") = 42,
           py::arg("max_cube_value") = 0, py::arg("filter_max_moves") = 5, py::arg("filter_threshold") = 0.08f,
           py::arg("truncation_depth") = -1, py::arg("decision_ply") = -1,
           py::arg("late_ply") = -1, py::arg("late_threshold") = -1, py::arg("truncation_ply") = -1,
           py::arg("cube_ply") = -1, py::arg("cube_late_ply") = -1,
           py::arg("force_boards") = py::none(), py::arg("progress") = py::none(),
           py::arg("target_se") = 0.0, py::arg("max_batches") = 1)
        .def("cancel", &DirectCubefulEngine::cancel,
             "Stop an in-progress rollout (thread-safe); it raises RolloutCancelled. "
             "Stays set until reset_cancel().")
        .def("reset_cancel", &DirectCubefulEngine::reset_cancel)
        .def("is_cancelled", &DirectCubefulEngine::is_cancelled);
}

} // namespace bgbot::python
