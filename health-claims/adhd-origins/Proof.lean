import Std

namespace ADHDOrigins

/-- Hypothetical counts cross-classified by fixed reference criteria and recorded
diagnosis. The fields partition the snapshot population. -/
structure Snapshot where
  missedCases : Nat
  recordedCases : Nat
  recordsOutsideDefinition : Nat
  unrecordedNonCases : Nat

def Snapshot.cases (snapshot : Snapshot) : Nat :=
  snapshot.missedCases + snapshot.recordedCases

def Snapshot.recorded (snapshot : Snapshot) : Nat :=
  snapshot.recordedCases + snapshot.recordsOutsideDefinition

def Snapshot.population (snapshot : Snapshot) : Nat :=
  snapshot.cases + snapshot.recordsOutsideDefinition + snapshot.unrecordedNonCases

/-- With constant missed-case counts and constant records outside the reference
definition, differences in records track differences in reference case counts. -/
theorem casesRiseIfBothErrorCountsFixed (earlier later : Snapshot)
    (missedFixed : earlier.missedCases = later.missedCases)
    (outsideFixed : earlier.recordsOutsideDefinition = later.recordsOutsideDefinition)
    (recordsRose : earlier.recorded < later.recorded) :
    earlier.cases < later.cases := by
  unfold Snapshot.recorded at recordsRose
  unfold Snapshot.cases
  omega

/-- Equal population sizes and the same recorded increase admit two reference
case trends. The counts below are constructed for this proof. -/
theorem sameObservedRiseAdmitsDifferentCaseTrends :
    ∃ earlier improvedDetection moreCases : Snapshot,
      earlier.population = improvedDetection.population ∧
      earlier.population = moreCases.population ∧
      earlier.recorded < improvedDetection.recorded ∧
      improvedDetection.recorded = moreCases.recorded ∧
      earlier.cases = improvedDetection.cases ∧
      earlier.cases < moreCases.cases := by
  let earlier : Snapshot := ⟨6, 6, 0, 88⟩
  let improvedDetection : Snapshot := ⟨4, 8, 0, 88⟩
  let moreCases : Snapshot := ⟨8, 8, 0, 84⟩
  exact ⟨earlier, improvedDetection, moreCases, by decide⟩

end ADHDOrigins
