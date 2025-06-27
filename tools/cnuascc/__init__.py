# SPDX-License-Identifier: Apache-2.0
"""CnuasCC, the device compiler for the CnuasGPU accelerator.

The package is split so that each stage can be tested on its own: lexer,
parser, nodes (the syntax tree and the type system), and sema (name
resolution and type checking).
"""
