# Research premise: use offline jets to train better HLT-only classifiers

**We want to improve jet classification from HLT inputs by using richer offline
jets during training. At inference, the deployed model must use HLT inputs only.**

This is the central research problem. Reconstruction, teacher distillation,
embedding prediction and other auxiliary objectives are possible approaches
to it. Success or failure of one approach does not settle the broader premise.

This document explains the idea for a new collaborator. Exact data roles,
allowed supervision, model graphs, losses and evaluation rules belong to each
campaign's active plan, versioned contracts and immutable specification.

## 1. The two views of a jet

We study paired HLT and offline descriptions of the same underlying jet.
The **HLT view** contains the inputs available to the classifier at the trigger
decision point. The **offline view** provides a richer reference description
that we can use when developing and training the model.

Depending on the dataset and reconstruction, the views can differ in particle
content, kinematics, identification, tracking measurements or resolution.
Their precise differences are experimental definitions, not assumptions that
every offline feature is always better or available in every campaign.

The offline view may reveal structure that is harder to learn from labels and
HLT measurements alone. Our question is whether it can teach the HLT model
useful representations, distinctions or training signals that improve its
classification of future jets.

Some repository campaigns use a controlled HLT-like proxy; later campaigns
use paired HLT/offline views from simulation. Claims must match the actual
input contract. In particular, `fixed_hlt_v3_track_dominant_proxy` is a proxy,
not a measurement of real detector HLT performance.

## 2. Training has extra information; inference does not

A conceptual training example is:

```text
(HLT jet, paired offline jet, class label)
```

Training can use the offline jet to produce an additional target or a teacher's
supervision. Those signals can change the student's learned weights.
For a new jet at inference, the computation must have the form:

```text
class scores = trained_HLT_model(new_HLT_jet)
```

There is no per-jet offline argument in that deployed function. The model
carries what it learned in its parameters; it does not receive the new jet's
offline reconstruction when making a prediction.

```mermaid
flowchart LR
    subgraph Training
        H[HLT jet] --> S[HLT student]
        O[Paired offline jet] --> T[Teacher or target builder]
        S --> L[Classification and supervision losses]
        T --> L
        Y[Class label] --> L
        L -->|Update weights| S
    end
    S -. Export student weights and allowed graph .-> F
    subgraph Inference
        N[New HLT jet] --> F[Trained HLT classifier]
        F --> P[Class scores]
    end
```

In the recent reconstruction experiments, auxiliary predictors and decoders
were discarded for deployed classification. More generally, a future method
could retain an auxiliary computation if its entire inference path uses HLT
inputs and its cost is explicitly included in the registered deployment graph.

## 3. Ways offline jets can help during training

| Approach | What the offline information supplies | What the deployed student receives |
| --- | --- | --- |
| Teacher-output distillation | Class probabilities or logits from a richer-information teacher | HLT inputs |
| Embedding supervision | A target representation learned by a teacher | HLT inputs |
| Reconstruction supervision | Targets describing offline particles or jet properties | HLT inputs |
| Relational or contrastive supervision | Desired similarities, differences or relationships between representations | HLT inputs |

These are families of possible methods, not permission to add every loss to
an existing execution. A campaign must declare its actual targets and their
allowed data roles before running it.

For example, an HLT student may predict an offline teacher's embedding from
the HLT jet. The prediction loss shapes the HLT encoder, even if the predictor
head is later removed. The deployed classifier benefits only if that training
signal improves features useful for classification.

Likewise, reconstruction is useful for our purpose only insofar as learning
to predict offline structure improves the HLT classifier. A lower auxiliary
reconstruction loss is not itself the research objective.

## 4. What we can reasonably hope to learn

Offline supervision can help a finite model use the available HLT information
more effectively. It might supply a better training target, reveal useful
correlations or organize the representation in a way that generalizes better.

It cannot supply a missing per-jet measurement at inference. If two jets are
indistinguishable in the supplied HLT inputs, an HLT-only model cannot use
their unobserved offline differences to give different predictions. It can
learn statistical relationships, but exact recovery of every offline detail
is neither guaranteed nor required for improved classification.

This distinction matters when choosing supervision. A target may be rich in
offline information yet difficult to infer from HLT, irrelevant to the desired
classification, or harmful to optimization. More supervision does not guarantee
a better classifier.

The premise is therefore **to improve learning and generalization from HLT
measurements using offline supervision**, rather than to assume the student
can reproduce everything an offline reconstruction knows.

## 5. The comparisons that give the result meaning

| Model or reference | Training information | Inference inputs | Role in the study |
| --- | --- | --- | --- |
| Ordinary HLT baseline, often M0HLT | HLT jets and labels | HLT | Establish performance without the added offline supervision |
| HLT student with offline supervision | HLT jets, labels and declared offline-derived targets | HLT | Candidate method |
| Strong existing HLT student, such as W5 | HLT jets, labels and its registered teacher supervision | HLT | Establish whether a new method adds value beyond an existing transfer method |
| Offline classifier or richer-information oracle | Offline or combined inputs as explicitly declared | Richer inputs | Reference or diagnostic; not an HLT-only deployment candidate |

The offline model provides a useful reference for the performance gap. It is
not a guaranteed mathematical ceiling for every trained model and metric.

Two questions must be kept separate:

1. Does offline-assisted training improve on an ordinary HLT baseline?
2. Does the proposed additional method improve on a strong HLT student that
   already uses offline supervision?

For instance, D20 can have positive recovery relative to M0HLT while adding
little over W5. In that case, the total gain cannot all be attributed to the
new reconstruction objective.

Controls for LR, parameter averaging, training budget and auxiliary computation
help determine whether improvements require the proposed offline information
or arise from other changes in the training procedure.

## 6. The HLT-only boundary includes preprocessing

Checking the main network's argument list is not enough. Features, jet axes,
normalization application, masks, graph construction and score processing for
a new jet must all be computable from the allowed HLT inputs and fixed learned
parameters or constants.

Examples of violating that boundary include using the new jet's offline axis
to form HLT-relative features, querying an offline teacher for its prediction
at deployment, or reading a saved offline target by the new jet's identity.
Source identities and degradation-construction indices are metadata, not
deployable input features.

Predicted offline-like quantities computed entirely from HLT are allowed in
principle; actual offline measurements for that new jet are different inputs.
Every retained computation must still satisfy the campaign's graph and resource
requirements. HLT-only inputs are necessary for our goal, while practical trigger
latency and memory suitability require their own measurements.

Offline reference evaluations on held-out data require their own declared
roles and permissions. They do not authorize offline inputs in the student's
forward pass. TRAIN teacher banks remain training supervision, and final-test
access remains subject to the repository's locks.

## 7. What counts as useful progress

The outcome is better classification using the same allowed HLT view. Depending
on the campaign, we measure macro AUC, class-versus-QCD rejection at fixed signal
efficiency, calibration or other predeclared quantities. For Hbb, R50 measures
QCD rejection at 50% Hbb efficiency; it is different from macro AUC.

Recovery often expresses a fraction of a reference performance gap:

```text
recovery = 100 * (student_metric - HLT_baseline_metric)
               / (offline_reference_metric - HLT_baseline_metric)
```

Use matching populations, seeds, readouts and metric definitions. This fraction
is not the percentage of missing particles or physical information recovered.
It also does not establish an additional benefit over W5 unless that comparison
is made explicitly.

Convincing progress needs repeated improvements over appropriate controls,
honest reporting of class tradeoffs, and selection/evaluation rules fixed in
advance. A single favorable seed or selected validation peak is a finding to
investigate, not a guarantee about the next run. Development validation is not
an independent final-test result.

## 8. How this relates to the reconstruction work

Reconstruction was one attempt to transfer offline information into an HLT
representation. Our experiments found conditional gains and substantial
sensitivity to training dynamics. They have not established a dependable
additional benefit over embedding distillation across seeds.

The broader premise remains the same when we reconsider that method:
**use paired offline jets to help train a better classifier, then predict using
HLT inputs alone**. A future approach should name the information being taught,
explain how the student can use it from HLT, and test its contribution against
strong matched controls.

For the experimental history, results, failed hypotheses and current open work,
read the [reconstruction research handoff](LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md)
and [earlier R8/R24 retrospective](LUKA_RECONSTRUCTION_JOURNEY.md).
For exact reusable requirements, see the [data contract](DATA_CONTRACT.md),
[experiment contract](EXPERIMENT_CONTRACT.md) and the applicable campaign's
active scientific plan. This conceptual overview changes no contract or
existing execution.
