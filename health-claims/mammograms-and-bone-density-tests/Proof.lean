import Std

namespace MammogramsAndBoneDensityTests

-- Measured survival is the time from diagnosis to death.
def measuredSurvival (diagnosis death : Nat) : Nat :=
  death - diagnosis

theorem earlierDiagnosisIncreasesMeasuredSurvival
    (earlier later death : Nat)
    (diagnosedEarlier : earlier < later)
    (diagnosedBeforeDeath : later ≤ death) :
    measuredSurvival later death < measuredSurvival earlier death := by
  unfold measuredSurvival
  omega

-- Each pair describes the same hypothetical population size and time horizon.
structure OsteoporosisScreeningOutcome where
  lowBoneDensityDiagnoses : Nat
  fractures : Nat

theorem moreDiagnosesCanLeaveFracturesUnchanged :
    ∃ usualCare screened : OsteoporosisScreeningOutcome,
      usualCare.lowBoneDensityDiagnoses < screened.lowBoneDensityDiagnoses ∧
      usualCare.fractures = screened.fractures := by
  exact ⟨⟨10, 5⟩, ⟨20, 5⟩, by decide, rfl⟩

end MammogramsAndBoneDensityTests
