"""Toy copy-on-write (CoW) page store. A toy illustration on synthetic data.

Inspired by Hartman et al., "Introducing Branched-Database TDD: Copy-on-Write
Branching as the Missing Economics of Test-Driven Development on Real Data"
(arXiv:2612.12223).

This is not a database and not a model of any real system. It keeps one idea:
a branch starts by sharing all of its parent's fixed-size pages, and it copies
a page only the first time a test writes into that page. Everything here
(page size, column count, write patterns, skew exponent) is the toy's own choice.

Standard library only: cells live in a flat array('h') (signed 16-bit), so a
page copy is one array slice and the whole parent is a few megabytes.
"""
import hashlib
import itertools
import sys
from array import array

ROWS_PER_PAGE = 64                      # toy page holds 64 rows
N_COLS = 4                              # toy rows have 4 integer columns
PAGE_CELLS = ROWS_PER_PAGE * N_COLS     # cells per page

# Clears the sign bit of a 16-bit value's high byte, so parent values are 0..32767.
_CLEAR_SIGN = bytes(i & 0x7F for i in range(256))


class ParentTable:
    """A synthetic table stored as one flat array of pages (the shared parent)."""

    def __init__(self, n_rows, rng):
        if n_rows % ROWS_PER_PAGE != 0:
            raise ValueError("toy table size must be a whole number of pages")
        self.n_rows = n_rows
        self.n_pages = n_rows // ROWS_PER_PAGE
        n_cells = n_rows * N_COLS
        # Seeded random bytes -> little-endian int16 values with the sign bit
        # cleared, so every parent value is non-negative and negative test
        # markers can never collide with parent data.
        raw = bytearray(rng.getrandbits(16 * n_cells).to_bytes(2 * n_cells, "little"))
        raw[1::2] = raw[1::2].translate(_CLEAR_SIGN)
        cells = array("h")
        cells.frombytes(bytes(raw))
        if sys.byteorder != "little":
            cells.byteswap()
        self.cells = cells

    def digest(self):
        """Hash of every parent byte, used to check that branches never leak writes."""
        return hashlib.sha256(self.cells.tobytes()).hexdigest()

    def value(self, row, col):
        """Read one cell straight from the parent."""
        return self.cells[row * N_COLS + col]


class Branch:
    """A disposable branch. Creating it copies no pages, only an empty map."""

    def __init__(self, parent):
        self.parent = parent
        self.private = {}       # page id -> this branch's own copy of that page
        self.pages_copied = 0   # the per-cycle copy cost the demo measures

    def read(self, row, col):
        """Read from the branch copy if one exists, else read through to the parent."""
        page_id, off = divmod(row, ROWS_PER_PAGE)
        page = self.private.get(page_id)
        if page is None:
            return self.parent.cells[row * N_COLS + col]
        return page[off * N_COLS + col]

    def write(self, row, col, value):
        """Write one cell. The first write to a page copies that page."""
        page_id, off = divmod(row, ROWS_PER_PAGE)
        page = self.private.get(page_id)
        if page is None:
            start = page_id * PAGE_CELLS
            page = self.parent.cells[start:start + PAGE_CELLS]  # slice = new array
            self.private[page_id] = page
            self.pages_copied += 1
        page[off * N_COLS + col] = value

    def discard(self):
        """Throw the branch away. The parent is never touched."""
        self.private.clear()


def make_skew_sampler(n_rows, rng, exponent=1.1):
    """Zipf-like hot rows scattered across the table (a few rows get most writes)."""
    cdf = list(itertools.accumulate(1.0 / k ** exponent for k in range(1, n_rows + 1)))
    perm = list(range(n_rows))
    rng.shuffle(perm)            # hot rows sit on random pages
    return cdf, perm


def pick_rows(pattern, n_rows, w, rng, skew):
    """Rows one toy test cycle writes to, for one of three toy write patterns."""
    if pattern == "uniform":
        return [rng.randrange(n_rows) for _ in range(w)]
    if pattern == "clustered":
        start = rng.randrange(n_rows - w + 1)
        return list(range(start, start + w))
    if pattern == "skewed":
        cdf, perm = skew
        return rng.choices(perm, cum_weights=cdf, k=w)
    raise ValueError("unknown pattern: " + pattern)


def expected_pages_uniform(n_pages, w):
    """Expected distinct pages hit by w independent uniform row writes."""
    return n_pages * (1.0 - (1.0 - 1.0 / n_pages) ** w)


def expected_pages_clustered(w):
    """Expected pages spanned by w contiguous rows with a random start offset."""
    return 1.0 + (w - 1) / ROWS_PER_PAGE
