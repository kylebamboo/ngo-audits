import Std

namespace DiabetesAndMetformin

-- A cohort contributes first diagnoses in two disjoint periods. Comparisons
-- assume equal starting cohort sizes and the same follow-up windows.
structure FollowUp where
  earlyDiagnoses : Nat
  laterDiagnoses : Nat

def cumulativeDiagnoses (cohort : FollowUp) : Nat :=
  cohort.earlyDiagnoses + cohort.laterDiagnoses

theorem earlyAdvantagePersistsWhenLaterDiagnosesAreNoHigher
    (control intervention : FollowUp)
    (earlyAdvantage : intervention.earlyDiagnoses < control.earlyDiagnoses)
    (laterNoHigher : intervention.laterDiagnoses ≤ control.laterDiagnoses) :
    cumulativeDiagnoses intervention < cumulativeDiagnoses control := by
  unfold cumulativeDiagnoses
  omega

-- Each invented cohort can contain 100 people. The two scenarios share the
-- same early counts but differ in the number first diagnosed in late follow-up.
theorem sameEarlyAdvantageAllowsDifferentCumulativeResults :
    ∃ control sustained catchUp : FollowUp,
      sustained.earlyDiagnoses = catchUp.earlyDiagnoses ∧
      sustained.earlyDiagnoses < control.earlyDiagnoses ∧
      cumulativeDiagnoses sustained < cumulativeDiagnoses control ∧
      cumulativeDiagnoses catchUp = cumulativeDiagnoses control := by
  refine ⟨⟨20, 10⟩, ⟨10, 10⟩, ⟨10, 20⟩, ?_⟩
  decide

end DiabetesAndMetformin
