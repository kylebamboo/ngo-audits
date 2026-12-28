# Health claims evidence review

Eight starter dossiers examine disputed U.S. health claims, including the legitimate concerns that broad claims can obscure. Each topic has a sourced evidence brief, a plan for expanding the inquiry, and a Lean 4 model of a specific inference. The clinical evidence is evaluated in the briefs. The proofs verify implications or exhibit counterexamples under stated assumptions, using hypothetical data.

| Topic | Question | Research plan | Lean model |
| --- | --- | --- | --- |
| [Fluoride](fluoride/README.md) | How do dental benefits and neurodevelopment evidence vary with exposure? | [Plan](fluoride/AGENT_PLAN.md) | [Proof](fluoride/Proof.lean) |
| [Food ingredient safety](food-ingredient-safety/README.md) | How do dose, exposure, and review rules affect a safety claim? | [Plan](food-ingredient-safety/AGENT_PLAN.md) | [Proof](food-ingredient-safety/Proof.lean) |
| [ADHD origins](adhd-origins/README.md) | What do genetic findings and rising diagnosis rates each tell us? | [Plan](adhd-origins/AGENT_PLAN.md) | [Proof](adhd-origins/Proof.lean) |
| [Mammograms and bone density tests](mammograms-and-bone-density-tests/README.md) | When does screening detect more disease or prevent serious outcomes? | [Plan](mammograms-and-bone-density-tests/AGENT_PLAN.md) | [Proof](mammograms-and-bone-density-tests/Proof.lean) |
| [Menopause and HRT](menopause-and-hrt/README.md) | How do treatment goals, timing, and baseline risks change the reading of HRT evidence? | [Plan](menopause-and-hrt/AGENT_PLAN.md) | [Proof](menopause-and-hrt/Proof.lean) |
| [Vitamins A and D](vitamins-a-and-d/README.md) | What changes between correcting a deficiency and supplementing an already replete population? | [Plan](vitamins-a-and-d/AGENT_PLAN.md) | [Proof](vitamins-a-and-d/Proof.lean) |
| [Diabetes and metformin](diabetes-and-metformin/README.md) | What does metformin achieve, and how do clinical context and treatment goals change its role? | [Plan](diabetes-and-metformin/AGENT_PLAN.md) | [Proof](diabetes-and-metformin/Proof.lean) |
| [Gabapentin overprescribing](gabapentin-overprescribing/README.md) | What data can distinguish increased prescribing from inappropriate use? | [Plan](gabapentin-overprescribing/AGENT_PLAN.md) | [Proof](gabapentin-overprescribing/Proof.lean) |

## Working across topics

The [shared research plan](AGENT_PLAN.md) defines how topic leads assign work, document evidence, and reconcile findings. Individual plans specify the questions, outputs, and review criteria for each topic.

## Run the proofs

Install Lean using [elan](https://github.com/leanprover/elan). The root toolchain file pins the Lean version. From this directory, run:

```sh
./check-proofs.sh
```

The eight files use Lean's standard library. Run `lean fluoride/Proof.lean` to check an individual proof.
