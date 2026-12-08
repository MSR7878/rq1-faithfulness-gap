"""RQ1 Tier 8 shim: WOMBAT's wombat/visualisation/datavis.py imports pymupdf (PDF drawing) at module level. Tier 8 never draws,
so this empty stand-in only lets `wombat.ground_truth` (which imports the visualisation module) be imported. WOMBAT files are
not edited."""
pymupdf = None
