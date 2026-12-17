"""Appendix A text controls for the four bearing classes and the three-class PU subset."""

ANCHOR_MODES = (
    "expert",
    "class_names",
    "swapped_mechanisms",
    "learnable",
    "paraphrase",
    "long_description",
)
PU_CLASSES = ("normal", "inner", "outer")
APPENDIX_CLASSES = (*PU_CLASSES, "ball")
HEADINGS = ("Normal bearing state", "Inner race fault", "Outer race fault", "Rolling element fault")

# Wording and punctuation from the submitted manuscript, Appendix A.
EXPERT = (
    "The inner raceway, outer raceway, and rolling elements have no localized bearing defect within the defined "
    "label set. Vibration mainly reflects normal rotation, rolling contact, and background excitation. A persistent "
    "sequence of defect-related impulsive transients is not expected. Occasional disturbances or vibration from "
    "other machine components do not, by themselves, define a localized bearing fault.",
    "A localized defect on the inner raceway produces repeated impacts as rolling elements pass over the damaged "
    "region. The impacts can excite short resonant transients. Their characteristic repetition is associated with "
    "the ball-pass frequency of the inner race (BPFI). For a rotating inner race, impact amplitudes may be "
    "modulated as the defect moves through the load zone.",
    "A localized defect on the outer raceway produces repeated impacts as rolling elements pass over the damaged "
    "region. The impacts can excite short resonant transients. Their characteristic repetition is associated with "
    "the ball-pass frequency of the outer race (BPFO). For a stationary defect under steady loading, the repeated "
    "transients may have relatively consistent amplitudes.",
    "A localized defect on a ball or roller produces impacts when the damaged surface contacts the inner or outer "
    "raceway. Vibration may contain resonant transients associated with rolling element spin, including harmonics "
    "of the ball-spin frequency (BSF). Changes in contact and motion through the load zone can modulate impact "
    "strength and make the observed repetition less regular.",
)

PARAPHRASE = (
    "Within the specified classes, the bearing has no local damage on either raceway or on its rolling elements. "
    "The vibration arises mainly from rotation, rolling contact, and background excitation. Defect-related impulses "
    "are not expected to recur persistently. An isolated disturbance, or vibration originating elsewhere in the "
    "machine, is insufficient by itself to identify a localized bearing defect.",
    "Rolling elements repeatedly crossing a damaged spot on the inner raceway generate impacts. Each impact may "
    "trigger a brief resonant response. The recurrence of these transients is associated with the ball-pass frequency "
    "of the inner race (BPFI). As the inner race rotates, the defect passes through the load zone, which may modulate "
    "the amplitude of the impacts.",
    "Each passage of a rolling element over a damaged spot on the outer raceway produces an impact that may excite "
    "a brief resonance. The impacts recur at a characteristic rate associated with the ball-pass frequency of the "
    "outer race (BPFO). When the defect stays in place and loading is steady, successive transients may have "
    "similar amplitudes.",
    "Impacts occur when a locally damaged area of a ball or roller comes into contact with the inner or outer "
    "raceway. The vibration may exhibit resonant transients related to rolling element spin, including harmonics "
    "of the ball-spin frequency (BSF). Variations in contact and in motion through the load zone can alter impact "
    "strength and make the impacts recur less regularly.",
)

# Extend each original paragraph using only observations already stated in it.
ELABORATIONS = (
    " Thus an isolated vibration event can occur in the normal state. What is absent from this description is a "
    "sustained train of impacts attributable to local damage on one of the bearing surfaces.",
    " Here the recurrence of the impacts describes how often rolling elements encounter the damaged spot. Their "
    "amplitude describes how strongly each encounter excites vibration as the spot passes through the load zone.",
    " Here the source of successive impacts remains at the same location on the outer raceway. Under steady loading, "
    "rolling elements repeatedly striking that location may therefore excite transients of similar amplitude.",
    " The damaged area lies on the rolling element itself. As contact and motion vary through the load zone, "
    "the resulting impacts can differ in strength, and their recurrence may appear less regular.",
)


def anchor_texts(mode, class_names):
    classes = tuple(class_names)
    if classes not in (PU_CLASSES, APPENDIX_CLASSES):
        raise ValueError("Expected normal/inner/outer, optionally followed by ball")
    count = len(classes)
    headings = [f"Fault diagnosis result: {name}." for name in HEADINGS[:count]]
    if mode in ("class_names", "learnable"):
        return headings
    if mode == "expert":
        bodies = EXPERT
    elif mode == "swapped_mechanisms":
        bodies = (EXPERT[0], EXPERT[2], EXPERT[1], EXPERT[3])
    elif mode == "paraphrase":
        bodies = PARAPHRASE
    elif mode == "long_description":
        bodies = [body + extra for body, extra in zip(EXPERT, ELABORATIONS, strict=True)]
    else:
        raise ValueError(f"Unknown anchor mode: {mode}")
    return [f"{heading} {body}" for heading, body in zip(headings, bodies[:count], strict=True)]


def descriptions(count, variant="full"):
    classes = APPENDIX_CLASSES[:count]
    if variant == "simple":
        return [f"Class {c}" for c in "ABCD"[:count]]
    if variant in ("learnable", "no_semantic"):
        return [None] * count
    return anchor_texts(variant if variant in ANCHOR_MODES else "expert", classes)
