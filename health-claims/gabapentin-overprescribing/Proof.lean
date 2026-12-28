import Std

namespace GabapentinOverprescribing

-- Each count is of distinct starts in a fixed observation window.
-- Suppose an audit can classify every start by label status and clinical
-- appropriateness independently, with no missing or indeterminate cases.
structure PrescribingAudit where
  appropriateOnLabel : Nat
  inappropriateOnLabel : Nat
  appropriateOffLabel : Nat
  inappropriateOffLabel : Nat

def appropriateStarts (audit : PrescribingAudit) : Nat :=
  audit.appropriateOnLabel + audit.appropriateOffLabel

def inappropriateStarts (audit : PrescribingAudit) : Nat :=
  audit.inappropriateOnLabel + audit.inappropriateOffLabel

def totalStarts (audit : PrescribingAudit) : Nat :=
  appropriateStarts audit + inappropriateStarts audit

def offLabelStarts (audit : PrescribingAudit) : Nat :=
  audit.appropriateOffLabel + audit.inappropriateOffLabel

theorem moreTotalStartsWithNoMoreAppropriateStartsImpliesMoreInappropriateStarts
    (earlier later : PrescribingAudit)
    (totalGrew : totalStarts earlier < totalStarts later)
    (appropriateDidNotGrow : appropriateStarts later ≤ appropriateStarts earlier) :
    inappropriateStarts earlier < inappropriateStarts later := by
  unfold totalStarts at totalGrew
  omega

-- The original counts give 100 total, 40 off-label, and 30 inappropriate.
-- Each later audit gives 120 total and 60 off-label. Inappropriate starts
-- increase to 45 in one scenario and fall to 20 in the other.
theorem sameVolumeAndLabelTrendsCanHideOppositeAppropriatenessTrends :
    ∃ earlier laterA laterB : PrescribingAudit,
      totalStarts earlier < totalStarts laterA ∧
      offLabelStarts earlier < offLabelStarts laterA ∧
      totalStarts laterA = totalStarts laterB ∧
      offLabelStarts laterA = offLabelStarts laterB ∧
      inappropriateStarts earlier < inappropriateStarts laterA ∧
      inappropriateStarts laterB < inappropriateStarts earlier := by
  refine ⟨⟨50, 10, 20, 20⟩, ⟨50, 10, 25, 35⟩, ⟨55, 5, 45, 15⟩, ?_⟩
  decide

end GabapentinOverprescribing
