import Std

namespace MenopauseAndHRT

-- For an illustrative doubling of a baseline event rate, expressed as
-- whole events per equal-sized populations, compute the excess count.
def excessEventsWhenDoubled (baselineEvents : Nat) : Nat :=
  2 * baselineEvents - baselineEvents

theorem equalRelativeIncreaseCanYieldGreaterAbsoluteIncrease
    (lowerBaseline higherBaseline : Nat)
    (baselineOrder : lowerBaseline < higherBaseline) :
    excessEventsWhenDoubled lowerBaseline < excessEventsWhenDoubled higherBaseline := by
  unfold excessEventsWhenDoubled
  omega

-- Counts and weights are invented. Ten additional symptom improvements
-- are valued at 10 units. Each additional harmful event costs 3 units.
theorem baselineRiskCanReverseWeightedComparison :
    ∃ lowerBaseline higherBaseline : Nat,
      lowerBaseline < higherBaseline ∧
      3 * excessEventsWhenDoubled lowerBaseline < 10 ∧
      10 < 3 * excessEventsWhenDoubled higherBaseline := by
  exact ⟨1, 5, by decide⟩

end MenopauseAndHRT
