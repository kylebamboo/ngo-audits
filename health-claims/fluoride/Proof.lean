import Std

namespace Fluoride

-- Concentrations are in tenths of a milligram per liter.
def targetConcentration : Nat := 7
def higherConcentration : Nat := 16

-- This is a model assumption about one hypothetical effect in a fixed
-- population and exposure window.
def Nondecreasing (harm : Nat → Prop) : Prop :=
  ∀ {lower higher : Nat}, lower ≤ higher → harm lower → harm higher

theorem targetHarm_implies_higherHarm
    {harm : Nat → Prop} (monotone : Nondecreasing harm)
    (targetHarm : harm targetConcentration) : harm higherConcentration :=
  monotone (by decide : targetConcentration ≤ higherConcentration) targetHarm

-- The thresholds below are choices for the logical examples.
private def thresholdHarm (threshold concentration : Nat) : Prop :=
  threshold ≤ concentration

private theorem threshold_nondecreasing (threshold : Nat) :
    Nondecreasing (thresholdHarm threshold) := by
  intro lower higher ordered lowerHarm
  change threshold ≤ lower at lowerHarm
  change threshold ≤ higher
  exact Nat.le_trans lowerHarm ordered

theorem higherHarm_compatible_with_no_targetHarm :
    ∃ harm : Nat → Prop, Nondecreasing harm ∧
      harm higherConcentration ∧ ¬ harm targetConcentration := by
  refine ⟨thresholdHarm 12, threshold_nondecreasing 12, ?_, ?_⟩
  · change 12 ≤ 16
    decide
  · change ¬ (12 ≤ 7)
    decide

theorem higherHarm_compatible_with_targetHarm :
    ∃ harm : Nat → Prop, Nondecreasing harm ∧
      harm higherConcentration ∧ harm targetConcentration := by
  refine ⟨thresholdHarm 6, threshold_nondecreasing 6, ?_, ?_⟩
  · change 6 ≤ 16
    decide
  · change 6 ≤ 7
    decide

end Fluoride
