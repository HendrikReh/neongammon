// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins

#pragma once

#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <utility>

#include <pybind11/pybind11.h>

#include "bgbot/rollout.h"

namespace bgbot::python {
namespace py = pybind11;

// Bridges rollout progress reports to a Python callable.
// Captures the first Python exception raised on a worker thread, cancels the
// rollout, and rethrows under the GIL once the C++ call returns.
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

} // namespace bgbot::python
