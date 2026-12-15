#pragma once

#include <Python.h>
#include <torch/csrc/stable/library.h>

#define _CONCAT(A, B) A##B
#define CONCAT(A, B) _CONCAT(A, B)

#define _STRINGIFY(A) #A
#define STRINGIFY(A) _STRINGIFY(A)

// A version of the STABLE_TORCH_LIBRARY_FRAGMENT macro that expands the NAME, i.e. so NAME
// could be a macro instead of a literal token.
#define STABLE_TORCH_LIBRARY_FRAGMENT_EXPAND(NAME, MODULE) \
  STABLE_TORCH_LIBRARY_FRAGMENT(NAME, MODULE)

// Expand the namespace before passing it to the stable implementation macro.
#define STABLE_TORCH_LIBRARY_IMPL_EXPAND(NAME, DEVICE, MODULE) \
  STABLE_TORCH_LIBRARY_IMPL(NAME, DEVICE, MODULE)

// REGISTER_EXTENSION allows the shared library to be loaded and initialized
// via python's import statement.
#define REGISTER_EXTENSION(NAME)                                               \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() {                                     \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,                 \
                                        STRINGIFY(NAME), nullptr, 0, nullptr}; \
    return PyModule_Create(&module);                                           \
  }
