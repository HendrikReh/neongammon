// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Minimal stable C-ABI facade for direct Rust/C FFI into the NeonGammon C++ core.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NEONGAMMON_C_ABI_VERSION 1u

typedef enum ng_status {
    NG_OK = 0,
    NG_ERR_NULL_ARG = 1,
    NG_ERR_INVALID_ARG = 2,
    NG_ERR_IO = 3,
    NG_ERR_INTERNAL = 4
} ng_status_t;

typedef enum ng_cube_owner {
    NG_CUBE_CENTERED = 0,
    NG_CUBE_PLAYER = 1,
    NG_CUBE_OPPONENT = 2
} ng_cube_owner_t;

typedef struct ng_engine ng_engine_t;

typedef struct ng_cube_info {
    int32_t cube_value;           // power of 2 in [1, 32768]
    int32_t owner;                // ng_cube_owner_t
    int32_t away1;                // 0 = money game, >0 = match away score
    int32_t away2;                // 0 = money game, >0 = match away score
    int32_t is_crawford;          // 0 or 1
    int32_t jacoby;               // 0 or 1 (money only)
    int32_t beaver;               // 0 or 1 (money only)
    int32_t max_cube_value;       // 0 = unlimited, >0 = structural cap
    float contact_x;              // < 0 uses default cube efficiency
    float contact_x_pip_slope;    // 0.0f for flat contact_x
} ng_cube_info_t;

typedef struct ng_eval_result {
    float probs[5];               // [P(win), P(gw), P(bw), P(gl), P(bl)]
    float cubeless_equity;
    float cubeful_equity;
} ng_eval_result_t;

typedef struct ng_cube_decision {
    float equity_nd;
    float equity_dt;
    float equity_dt_unbeavered;
    float equity_dp;
    float optimal_equity;
    int32_t should_double;        // 0 or 1
    int32_t should_take;          // 0 or 1
    int32_t is_beaver;            // 0 or 1
} ng_cube_decision_t;

// Returns NEONGAMMON_C_ABI_VERSION.
uint32_t neongammon_abi_version(void);

// Returns a static NUL-terminated description for a status code.
const char* ng_status_string(ng_status_t status);

// Create a lightweight PubEval engine handle (no external weight files).
ng_status_t ng_engine_create_pubeval(ng_engine_t** out_engine);

// Create a single-NN engine handle from a weights file.
ng_status_t ng_engine_create_nn(const char* weights_path,
                                int32_t n_hidden,
                                int32_t n_inputs,
                                ng_engine_t** out_engine);

// Destroy an engine handle (safe to call with NULL).
void ng_engine_destroy(ng_engine_t* engine);

// Evaluate a pre-roll board (26-int player-on-roll perspective) at `plies` (>= 1).
ng_status_t ng_eval_position(const ng_engine_t* engine,
                             const int32_t board[26],
                             const ng_cube_info_t* cube,
                             int32_t plies,
                             ng_eval_result_t* out_result);

// Compute a cube decision for a pre-roll board at `plies` (>= 1).
ng_status_t ng_cube_decision(const ng_engine_t* engine,
                             const int32_t board[26],
                             const ng_cube_info_t* cube,
                             int32_t plies,
                             ng_cube_decision_t* out_decision);

#ifdef __cplusplus
}  // extern "C"
#endif
