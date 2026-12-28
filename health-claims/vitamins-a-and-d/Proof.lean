import Std

namespace VitaminsAAndD

-- Each stratum has 100 participants per arm, the same clinical outcome
-- definition, and the same follow-up. Each participant contributes at most
-- one event. The counts and the strata are entirely hypothetical.
structure EventCounts where
  control : Nat
  supplemented : Nat

def EventCounts.valid (events : EventCounts) : Prop :=
  events.control ≤ 100 ∧ events.supplemented ≤ 100

theorem benefitLowersCombinedCountWhenOtherStratumIsUnchanged
    (lowStatus adequateStatus : EventCounts)
    (benefit : lowStatus.supplemented < lowStatus.control)
    (unchanged : adequateStatus.supplemented = adequateStatus.control) :
    lowStatus.supplemented + adequateStatus.supplemented <
      lowStatus.control + adequateStatus.control := by
  rw [unchanged]
  omega

theorem equalCombinedCountsCanMaskOppositeStratumEffects :
    ∃ lowStatus adequateStatus : EventCounts,
      lowStatus.valid ∧ adequateStatus.valid ∧
      lowStatus.supplemented < lowStatus.control ∧
      adequateStatus.control < adequateStatus.supplemented ∧
      lowStatus.supplemented + adequateStatus.supplemented =
        lowStatus.control + adequateStatus.control := by
  refine ⟨⟨12, 8⟩, ⟨4, 8⟩, ?_⟩
  unfold EventCounts.valid
  decide

end VitaminsAAndD
