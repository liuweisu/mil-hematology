"""Multiple-instance learning on cell-level blood data.

A *bag* is one blood sample; an *instance* is one cell measured within it. Only the
sample carries a label, which is the situation routine haematology data is in: the
analyser measures every cell, the report keeps a handful of summary numbers, and the
diagnosis is attached to the patient rather than to any single cell.
"""

__version__ = "0.1.0"
