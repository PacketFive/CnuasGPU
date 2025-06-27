# SPDX-License-Identifier: Apache-2.0
"""Diagnostics for the CnuasCC front end.

Every rejection carries a line and a column, because a compiler that says
only "syntax error" moves the work of finding the mistake back onto the
person who made it.
"""


class Diagnostic(Exception):
    """One error, located in the source."""

    def __init__(self, message, line, col, hint=None):
        self.message = message
        self.line = line
        self.col = col
        self.hint = hint
        super().__init__(str(self))

    def __str__(self):
        s = "%d:%d: error: %s" % (self.line, self.col, self.message)
        if self.hint:
            s += "\n  note: %s" % self.hint
        return s
