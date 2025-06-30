# SPDX-License-Identifier: Apache-2.0
"""Lexer for the CnuasCC device language.

The language is a small subset of C, described in docs/CnuasCC_Language.md.
The lexer is deliberately literal: no preprocessor, no string literals, no
character constants, and no wide or long suffixes. Anything it does not
recognise is an error rather than a token to be sorted out later, because a
device language that silently accepts host C is worse than one that refuses
it plainly.
"""

from .errors import Diagnostic

KEYWORDS = {
    "kernel", "void", "int", "float", "if", "else", "for", "while",
    "return", "break", "continue",
}

# The scanner takes the first entry that matches, so the table has to be
# tried longest first or <= would be read as < followed by =. Sorting here
# rather than relying on the order they are written in means a new operator
# can be added anywhere in the list below without breaking the ones that
# share a prefix.
#
# ++ and -- are present although the parser refuses them, so that the
# refusal can say what to write instead rather than reporting a stray
# character.
_PUNCTUATION = [
    "<<=", ">>=",
    "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "++", "--",
    "+", "-", "*", "/", "%", "=", "<", ">", "!", "~", "&", "|", "^",
    "(", ")", "{", "}", "[", "]", ";", ",",
]

PUNCTUATION = sorted(_PUNCTUATION, key=len, reverse=True)


class Token:
    __slots__ = ("kind", "text", "value", "line", "col")

    def __init__(self, kind, text, line, col, value=None):
        self.kind = kind        # kw, ident, int, float, punct, eof
        self.text = text
        self.value = value
        self.line = line
        self.col = col

    def __repr__(self):
        return "Token(%r, %r)" % (self.kind, self.text)


def _is_ident_start(ch):
    return ch.isalpha() or ch == "_"


def _is_ident(ch):
    return ch.isalnum() or ch == "_"


def tokenize(src):
    """Turn source text into a list of tokens, ending with an eof token."""
    toks = []
    i = 0
    line = 1
    bol = 0            # offset of the beginning of the current line
    n = len(src)

    def col(at):
        return at - bol + 1

    while i < n:
        ch = src[i]

        if ch == "\n":
            line += 1
            i += 1
            bol = i
            continue
        if ch in " \t\r":
            i += 1
            continue

        # Comments. Both forms, because a device language people actually
        # write in needs to be commentable.
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src.startswith("/*", i):
            end = src.find("*/", i + 2)
            if end < 0:
                raise Diagnostic("unterminated comment", line, col(i))
            line += src.count("\n", i, end)
            last_nl = src.rfind("\n", i, end)
            if last_nl >= 0:
                bol = last_nl + 1
            i = end + 2
            continue

        if _is_ident_start(ch):
            j = i
            while j < n and _is_ident(src[j]):
                j += 1
            word = src[i:j]
            kind = "kw" if word in KEYWORDS else "ident"
            toks.append(Token(kind, word, line, col(i)))
            i = j
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            is_float = False
            if src.startswith(("0x", "0X"), i):
                j = i + 2
                while j < n and (src[j] in "0123456789abcdefABCDEF"):
                    j += 1
                text = src[i:j]
                if len(text) == 2:
                    raise Diagnostic("hexadecimal literal has no digits",
                                     line, col(i))
                value = int(text, 16)
            else:
                while j < n and src[j].isdigit():
                    j += 1
                if j < n and src[j] == ".":
                    is_float = True
                    j += 1
                    while j < n and src[j].isdigit():
                        j += 1
                if j < n and src[j] in "eE":
                    is_float = True
                    j += 1
                    if j < n and src[j] in "+-":
                        j += 1
                    if j >= n or not src[j].isdigit():
                        raise Diagnostic("exponent has no digits",
                                         line, col(i))
                    while j < n and src[j].isdigit():
                        j += 1
                text = src[i:j]
                if j < n and src[j] in "fF":
                    # An f suffix means single precision, which is the only
                    # precision there is, so it is accepted and dropped.
                    is_float = True
                    j += 1
                value = float(text) if is_float else int(text)
            if j < n and _is_ident_start(src[j]):
                raise Diagnostic("a number may not be followed by %r"
                                 % src[j], line, col(j))
            toks.append(Token("float" if is_float else "int",
                              src[i:j], line, col(i), value))
            i = j
            continue

        for p in PUNCTUATION:
            if src.startswith(p, i):
                toks.append(Token("punct", p, line, col(i)))
                i += len(p)
                break
        else:
            raise Diagnostic("stray %r in source" % ch, line, col(i))

    toks.append(Token("eof", "", line, col(i)))
    return toks
