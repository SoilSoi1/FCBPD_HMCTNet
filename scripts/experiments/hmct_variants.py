from models import HCMorphSwinT


VARIANT_SPECS = {
    "hmct_net": {
        "name": "HMCT-Net",
        "description": "Final HMCT-Net: HC-Morph with adaptive branch gate, Stage-3 Swin W5.",
    },
    "hmct_no_hcmorph": {
        "name": "w/o HC-Morph",
        "description": "Replace HC-Morph local blocks with the original efficient local block.",
    },
    "hmct_no_center": {
        "name": "w/o center-surround",
        "description": "Remove the center-surround height contrast branch.",
    },
    "hmct_no_axis": {
        "name": "w/o axis context",
        "description": "Remove residual horizontal/vertical axis-context recalibration.",
    },
    "hmct_no_gate": {
        "name": "w/o branch gate",
        "description": "Replace adaptive HC-Morph branch selection with uniform branch averaging.",
    },
    "hmct_no_swin": {
        "name": "w/o Swin stages",
        "description": "Remove Swin token mixing from all stages.",
    },
    "hmct_swin_s3": {
        "name": "Swin at stage 3",
        "description": "Use Swin token mixing only in stage 3.",
    },
    "hmct_swin_s23": {
        "name": "Swin at stages 2-3",
        "description": "Use Swin token mixing in stages 2 and 3.",
    },
    "hmct_swin_s234": {
        "name": "Swin at stages 2-4",
        "description": "Use Swin token mixing in stages 2, 3, and 4.",
    },
    "hmct_swin_dense": {
        "name": "Dense all-stage Swin",
        "description": "Use the dense all-stage Swin setting.",
    },
    "hmct_w3": {
        "name": "Stage-3 Swin W3",
        "description": "Stage-3 Swin with 3x3 windows.",
    },
    "hmct_w5": {
        "name": "Stage-3 Swin W5",
        "description": "Stage-3 Swin with 5x5 windows.",
    },
    "hmct_w7": {
        "name": "Stage-3 Swin W7",
        "description": "Stage-3 Swin with 7x7 windows.",
    },
    "hmct_w9": {
        "name": "Stage-3 Swin W9",
        "description": "Stage-3 Swin with 9x9 windows.",
    },
    "hmct_w11": {
        "name": "Stage-3 Swin W11",
        "description": "Stage-3 Swin with 11x11 windows.",
    },
}


def variant_choices():
    return sorted(VARIANT_SPECS)


def variant_name(model_variant):
    return VARIANT_SPECS[model_variant]["name"]


def variant_description(model_variant):
    return VARIANT_SPECS[model_variant]["description"]


def build_variant_model(model_variant, num_classes=2):
    if model_variant == "hmct_net":
        return HCMorphSwinT(
            num_classes=num_classes,
            vit_depths=(0, 0, 6, 0),
            swin_window_size=5,
        )
    if model_variant == "hmct_no_hcmorph":
        return HCMorphSwinT(
            num_classes=num_classes,
            vit_depths=(0, 0, 6, 0),
            swin_window_size=5,
            local_block="efficient",
            neck_local_block="efficient",
        )
    if model_variant == "hmct_no_center":
        return HCMorphSwinT(
            num_classes=num_classes,
            vit_depths=(0, 0, 6, 0),
            swin_window_size=5,
            local_block="hc_morph_no_center",
            neck_local_block="hc_morph_no_center",
        )
    if model_variant == "hmct_no_axis":
        return HCMorphSwinT(
            num_classes=num_classes,
            vit_depths=(0, 0, 6, 0),
            swin_window_size=5,
            local_block="hc_morph_no_axis",
            neck_local_block="hc_morph_no_axis",
        )
    if model_variant == "hmct_no_gate":
        return HCMorphSwinT(
            num_classes=num_classes,
            vit_depths=(0, 0, 6, 0),
            swin_window_size=5,
            local_block="hc_morph_no_gate",
            neck_local_block="hc_morph_no_gate",
        )
    if model_variant == "hmct_no_swin":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 0, 0), swin_window_size=5)
    if model_variant == "hmct_swin_s3":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=5)
    if model_variant == "hmct_swin_s23":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 2, 6, 0), swin_window_size=5)
    if model_variant == "hmct_swin_s234":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 2, 6, 2), swin_window_size=5)
    if model_variant == "hmct_swin_dense":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(2, 2, 6, 2), swin_window_size=5)
    if model_variant == "hmct_w3":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=3)
    if model_variant == "hmct_w5":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=5)
    if model_variant == "hmct_w7":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=7)
    if model_variant == "hmct_w9":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=9)
    if model_variant == "hmct_w11":
        return HCMorphSwinT(num_classes=num_classes, vit_depths=(0, 0, 6, 0), swin_window_size=11)
    if model_variant == "hmct_branch_gate":
        return build_variant_model("hmct_net", num_classes=num_classes)
    raise ValueError(f"Unknown model_variant: {model_variant}")


# Backward-compatible alias used by copied utility scripts.
build_ablation_model = build_variant_model
