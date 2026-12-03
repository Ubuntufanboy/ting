"""Gate 0 ontology: fine classes, parents, MoisesDB and Slakh (General MIDI) aliases.

Rules (spec section 4 and C7):
- A fine class is the unit of a query. Every MoisesDB drum track type is merged into `drums`
  (Banquet evaluates drums as one stem).
- Parents are MoisesDB `stemName`s. Two fine classes with the same parent are *siblings*
  (hard negatives).
- All stems of the same fine class in a mixture are one target (duplicate-class aggregation).
- A fine-class query is a valid negative only if no stem of that class is in the mixture.
  A stem that has no fine class (`None`) still goes into the mixture; because its true class is
  unknown, a mixture containing one must not be used for negatives of its parent's classes.
"""
from __future__ import annotations

MOISES_FINE = {
    "bass_guitar": "bass_guitar",
    "bass_synthesizer_(moog_etc)": "bass_synth",
    "contrabass/double_bass_(bass_of_instrings)": "contrabass",
    "cello_(solo)": "cello_solo",
    "cello_section": "cello_section",
    "other_strings": "other_strings",
    "string_section": "string_section",
    "viola_(solo)": "viola_solo",
    "viola_section": "viola_section",
    "acoustic_guitar": "acoustic_guitar",
    "clean_electric_guitar": "clean_electric_guitar",
    "distorted_electric_guitar": "distorted_electric_guitar",
    "fx/processed_sound,_scratches,_gun_shots,_explosions_etc": "fx",
    "organ,_electric_organ": "organ",
    "other_sounds_(hapischord,_melotron_etc)": "other_keys_misc",
    "synth_lead": "synth_lead",
    "synth_pad": "synth_pad",
    "banjo,_mandolin,_ukulele,_harp_etc": "other_plucked",
    "a-tonal_percussion_(claps,_shakers,_congas,_cowbell_etc)": "percussion_atonal",
    "pitched_percussion_(mallets,_glockenspiel,_...)": "percussion_pitched",
    "electric_piano_(rhodes,_wurlitzer,_piano_sound_alike)": "electric_piano",
    "grand_piano": "grand_piano",
    "background_vocals": "background_vocals",
    "lead_female_singer": "lead_female_singer",
    "lead_male_singer": "lead_male_singer",
    "other_(vocoder,_beatboxing_etc)": "other_vocals",
    "brass_(trumpet,_trombone,_french_horn,_brass_etc)": "brass",
    "flutes_(piccolo,_bamboo_flute,_panpipes,_flutes_etc)": "flutes",
    "other_wind": "other_wind",
    "reeds_(saxophone,_clarinets,_oboe,_english_horn,_bagpipe)": "reeds",
}

PARENT = {
    "bass_guitar": "bass", "bass_synth": "bass", "contrabass": "bass",
    "drums": "drums",
    "cello_solo": "bowed_strings", "cello_section": "bowed_strings", "other_strings": "bowed_strings",
    "string_section": "bowed_strings", "viola_solo": "bowed_strings", "viola_section": "bowed_strings",
    "acoustic_guitar": "guitar", "clean_electric_guitar": "guitar", "distorted_electric_guitar": "guitar",
    "fx": "other",
    "organ": "other_keys", "other_keys_misc": "other_keys", "synth_lead": "other_keys",
    "synth_pad": "other_keys",
    "other_plucked": "other_plucked",
    "percussion_atonal": "percussion", "percussion_pitched": "percussion",
    "electric_piano": "piano", "grand_piano": "piano",
    "background_vocals": "vocals", "lead_female_singer": "vocals", "lead_male_singer": "vocals",
    "other_vocals": "vocals",
    "brass": "wind", "flutes": "wind", "other_wind": "wind", "reeds": "wind",
}
CLASSES = sorted(PARENT)
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# The Banquet "beyond four stems" groups, used only to report VDBO next to the long tail.
VDBO = {"vocals": "vocals", "drums": "drums", "bass": "bass"}
HEAD_CLASSES = ("drums", "bass_guitar", "lead_male_singer", "lead_female_singer")


def moises_class(stem_name: str, track_type: str) -> str:
    if stem_name == "drums":
        return "drums"
    c = MOISES_FINE.get(track_type)
    if c is None:
        raise KeyError(f"unmapped MoisesDB track type {stem_name!r} / {track_type!r}")
    if PARENT[c] != stem_name:
        raise ValueError(f"parent mismatch for {track_type!r}: {PARENT[c]} != {stem_name}")
    return c


# ---------------------------------------------------------------- General MIDI (Slakh) aliases
_GM = {
    "grand_piano": ["Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano"],
    "electric_piano": ["Electric Piano 1", "Electric Piano 2"],
    "other_keys_misc": ["Harpsichord", "Clavinet"],
    "percussion_pitched": ["Celesta", "Glockenspiel", "Music Box", "Vibraphone", "Marimba", "Xylophone",
                           "Tubular Bells", "Dulcimer", "Timpani", "Kalimba", "Steel Drums"],
    "organ": ["Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ", "Reed Organ"],
    "reeds": ["Harmonica", "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax", "Oboe", "English Horn",
              "Bassoon", "Clarinet", "Bagpipe", "Shanai"],
    "acoustic_guitar": ["Acoustic Guitar (nylon)", "Acoustic Guitar (steel)"],
    "clean_electric_guitar": ["Electric Guitar (jazz)", "Electric Guitar (clean)", "Electric Guitar (muted)"],
    "distorted_electric_guitar": ["Overdriven Guitar", "Distortion Guitar"],
    "contrabass": ["Acoustic Bass"],
    "bass_guitar": ["Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass", "Slap Bass 1", "Slap Bass 2"],
    "bass_synth": ["Synth Bass 1", "Synth Bass 2"],
    "other_strings": ["Violin", "Viola", "Cello", "Contrabass", "Tremolo Strings", "Pizzicato Strings", "Fiddle"],
    "string_section": ["String Ensemble 1", "String Ensemble 2"],
    "synth_pad": ["SynthStrings 1", "SynthStrings 2"] + [f"Pad {i}" for i in range(1, 9)],
    "synth_lead": [f"Lead {i}" for i in range(1, 9)],
    "brass": ["Trumpet", "Trombone", "Tuba", "Muted Trumpet", "French Horn", "Brass Section",
              "SynthBrass 1", "SynthBrass 2"],
    "flutes": ["Piccolo", "Flute", "Recorder", "Pan Flute", "Blown Bottle", "Shakuhachi", "Whistle", "Ocarina"],
    "other_plucked": ["Orchestral Harp", "Sitar", "Banjo", "Shamisen", "Koto"],
}
GM_FINE = {n.lower(): c for c, names in _GM.items() for n in names}


def slakh_class(program_name, is_drum: bool = False):
    """GM program name -> fine class, or None (in the mixture, never queried)."""
    if is_drum or program_name == "Drums":
        return "drums"
    if not program_name:
        return None
    p = program_name.strip().lower()
    if p in GM_FINE:
        return GM_FINE[p]
    # "Lead 1 (square)" / "Pad 2 (warm)" style names
    head = p.split(" (")[0]
    if head.startswith(("lead ", "pad ")):
        return GM_FINE.get(head)
    return None


def siblings(c: str):
    return [d for d in CLASSES if d != c and PARENT[d] == PARENT[c]]
