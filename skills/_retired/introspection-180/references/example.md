# Worked reversal

After the two failures in the demo, send this object as the fields of a draft. Run focus first with the original goal, the exact arithmetic constraint and the criterion of reconstructing seven units. All observations in this synthetic example are illustrative. Replace them with actual evidence.

```json
{
  "initial": "Seven units must be divided equally into two shares. Fractions are allowed.",
  "recurrence": "Two failed attempts discarded fractional precision. No third or fourth occurrence observed.",
  "attempts": [
    {
      "observation": "Both inputs were integers",
      "hypothesis": "The quotient should be integral",
      "basis": "The input types were integers",
      "action": "Compute 7 // 2",
      "expected": "The two shares sum to seven",
      "actual": "Two shares of three sum to six",
      "gap": "One unit is missing",
      "impact": "The allocation is too small",
      "feedback": "A different rounding rule was tried"
    },
    {
      "observation": "Rounding down lost one unit",
      "hypothesis": "Rounding to the closest integer will repair the total",
      "basis": "The floor was below the exact quotient",
      "action": "Round 7 / 2 to the nearest integer",
      "expected": "Two equal shares sum to seven",
      "actual": "Two shares of four sum to eight",
      "gap": "One extra unit",
      "impact": "Allocation exceeds the available amount",
      "feedback": "Both rules discard the half unit"
    }
  ],
  "problems": [
    {
      "attempt": 1,
      "category": "interpretation",
      "problem": "Unrequested restriction to integers",
      "cause": "Inferred output type from input type",
      "effect": "Lost one unit",
      "evidence": "3 times 2 equals 6",
      "root_link": "Rounding down removes a half per share"
    },
    {
      "attempt": 2,
      "category": "strategie",
      "problem": "Only the direction of rounding changed",
      "cause": "Kept the same output restriction",
      "effect": "Added one unit",
      "evidence": "4 times 2 equals 8",
      "root_link": "Rounding still removes fractional precision"
    }
  ],
  "links": [
    {
      "from": 1,
      "to": 2,
      "sign": 1,
      "evidence": "The second method retained the first integer constraint"
    }
  ],
  "confrontation": "The sign of the error changed but its magnitude did not. Both attempts imposed an integer result. No separate input, communication or execution fault was observed. The sum check caught both errors.",
  "root": "Rounding",
  "opposite": "Exactness",
  "opposition": "Keep the fraction until verification. Reject the hypothesis if the two exact shares fail to reconstruct the original amount.",
  "axioms": {
    "perception": "Inspect the remainder after division",
    "hypothese": "A fractional output is allowed unless ruled out",
    "recherche": "Find an exact representation of the quotient",
    "communication": "Report numerator and denominator explicitly",
    "decision": "Reject operations that discard a remainder",
    "execution": "Construct the fraction before formatting",
    "validation": "Multiply back on the original and an independent example"
  },
  "strategy": "Preserve the quotient as a rational number.",
  "plan": [
    "Restore the original seven units",
    "Represent the quotient as a fraction",
    "Reconstruct the original total and repeat on five units"
  ],
  "test": "Multiply each exact quotient by two and verify both totals",
  "stop": "Stop if either reconstructed amount differs",
  "preserve": "Keep equal shares and the original total"
}
```
