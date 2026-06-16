from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quality_agent.claim_extraction import extract_result_counts


class ClaimExtractionTests(unittest.TestCase):
    def test_extracts_gaht_result_counts(self) -> None:
        text = (
            "A total of 242 proteins showed significant changes in the CPA group and "
            "73 proteins in the SPIRO group. Twenty-six proteins were common to both "
            "regimens. The majority of proteins were unique to one antiandrogen: "
            "216 proteins were unique to CPA whereas 47 were unique to SPIRO."
        )
        claims = {(claim.name, claim.value) for claim in extract_result_counts(text)}
        self.assertIn(("cpa_significant", 242), claims)
        self.assertIn(("spiro_significant", 73), claims)
        self.assertIn(("shared_significant", 26), claims)
        self.assertIn(("cpa_unique", 216), claims)
        self.assertIn(("spiro_unique", 47), claims)

    def test_extracts_generic_scientific_numbers(self) -> None:
        text = (
            "The dataset contained 5416 proteins measured by the assay. "
            "Significance used adjusted p-value < 0.05. "
            "These numbers were close to the 245 and 91 significant proteins reported in the paper."
        )
        claims = {(claim.name, claim.value, claim.source) for claim in extract_result_counts(text)}
        self.assertIn(("generic:count:features_measured", 5416, "generic"), claims)
        self.assertIn(("generic:threshold:p_value", 0.05, "generic"), claims)
        self.assertIn(("generic:count:reported_scientific_result", 245, "generic"), claims)
        self.assertIn(("generic:count:reported_scientific_result", 91, "generic"), claims)


if __name__ == "__main__":
    unittest.main()
