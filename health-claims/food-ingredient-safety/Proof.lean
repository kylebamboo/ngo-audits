import Std

namespace FoodIngredientSafety

/-- A hazard means there is some exposure at which the hypothetical harm occurs. -/
def HasHazard (harmAt : Nat → Prop) : Prop := ∃ dose, harmAt dose

/-- The existence of a hazard cannot establish harm at a particular lower dose,
    even in a model where harm persists as dose increases. The numbers are arbitrary. -/
theorem hazardDoesNotImplyHarmAtLowerDose :
    ∃ harmAt : Nat → Prop,
      (∀ {lower upper : Nat}, lower ≤ upper → harmAt lower → harmAt upper) ∧
      HasHazard harmAt ∧ ¬ harmAt 2 := by
  refine ⟨fun dose => 10 ≤ dose, ?_, ⟨10, Nat.le_refl 10⟩, ?_⟩
  · intro lower upper ordered harmAtLower
    exact Nat.le_trans harmAtLower ordered
  · change ¬ (10 ≤ 2)
    decide

/-- Separate source bounds imply a bound on aggregate intake when their sum
    fits the benchmark. All inputs must use the same intake units. -/
theorem aggregateWithinBenchmark
    (sourceA sourceB boundA boundB benchmark : Nat)
    (sourceAWithinBound : sourceA ≤ boundA)
    (sourceBWithinBound : sourceB ≤ boundB)
    (boundsWithinBenchmark : boundA + boundB ≤ benchmark) :
    sourceA + sourceB ≤ benchmark :=
  Nat.le_trans (Nat.add_le_add sourceAWithinBound sourceBWithinBound) boundsWithinBenchmark

/-- Two sources can each fall below a benchmark while their sum exceeds it. -/
theorem individualIntakesDoNotBoundTotal :
    ∃ sourceA sourceB benchmark : Nat,
      sourceA ≤ benchmark ∧ sourceB ≤ benchmark ∧ benchmark < sourceA + sourceB := by
  exact ⟨6, 5, 10, by decide, by decide, by decide⟩

end FoodIngredientSafety
