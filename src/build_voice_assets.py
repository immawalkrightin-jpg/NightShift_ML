"""Generate offline Phone Guy neural voice clips (edge-tts) and studio DSP horror SFX WAVs.

Run once from repo root:
    .\\.venv\\Scripts\\python.exe src\\build_voice_assets.py
"""
from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import edge_tts
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "frontend" / "assets" / "voice"
SR = 22050

# Smooth vintage 1993 corporate training narrator (Nights 1-4 tape) + cold facility PA override (Night 4 breach)
VOICE = "en-US-ChristopherNeural"
PA_VOICE = "en-US-AndrewNeural"

# (filename, text, rate, pitch, voice_override)
VOICE_CLIPS = [
    ("n1_0.mp3", "Uh, hello? Welcome to... hold on, let me read the card here. Welcome to Fazbear Industrial Thermal Operations, Shift One. Management accepts zero liability for sudden servo actuation after midnight. Yeah, legal makes me read that part.", "-1%", "-1Hz", VOICE),
    ("n1_1.mp3", "Anyway, your left monitor runs the security cameras, and the right one runs the coolant pumps and oxygen turbines. Do not let the room hit sixty degrees, or they literally take melted cabling out of your paycheck. Happened to the last guy. Well... mostly the cabling part.", "-1%", "-1Hz", VOICE),
    ("n1_2.mp3", "Oh, and Freddy and Bonnie tend to wander off the stage at night. Nothing to panic about, just... if you hear footsteps close in either hallway, shut the steel blast doors with Q or E, and watch that backup battery until six A.M.", "-1%", "-1Hz", VOICE),
    ("n1_3.mp3", "You will be fine. Probably. Thank you for choosing Fazbear Industrial.", "-2%", "-1Hz", VOICE),

    ("n2_0.mp3", "Hey, welcome back to Shift Two! Honestly, glad to see the chair is not empty tonight. Congratulations on retaining all major limbs, as the handbook says.", "-1%", "-1Hz", VOICE),
    ("n2_1.mp3", "Quick heads up for tonight: Chica likes wandering into the kitchen, and management cut the kitchen camera budget last summer, so you are stuck using the audio threat scanner in there.", "-1%", "-1Hz", VOICE),
    ("n2_2.mp3", "Problem is, the main coolant pipes run right behind that kitchen wall, so if she stays in there banging around, room temp climbs fast. You are cleared to fire the hallway sonic pulse from the floor cams. Legal calls it humane acoustic deterrence. Hang in there.", "-1%", "-1Hz", VOICE),

    ("n3_0.mp3", "Hello? Shift Three! Halfway through the week. Uh, tonight's training tape is supposed to cover Air Duct Containment, so flip your camera map to the Vents layer with Tab.", "-1%", "-1Hz", VOICE),
    ("n3_1.mp3", "Mangle does not even bother with the hallways anymore, she crawls straight through the overhead metal ducts from the backroom. Drop your movable vent snare on nodes two through four to bounce her back around.", "-1%", "-1Hz", VOICE),
    ("n3_2.mp3", "And uh... if you see a dark bear slumped over in Prize Corner? That is Lefty. Keep the room cool and stay quiet on the mic, because once that thing wakes up, it uses both the halls and the vents. Alright... stay quiet.", "-2%", "-1Hz", VOICE),

    ("n4_intro.mp3", "Hey, hello! Welcome to Shift Four. Peak thermal load tonight on the pumps and turbines, and per the corporate memo, Pirate Cove unit Foxy remains permanently decommissioned and completely offline.", "-1%", "-1Hz", VOICE),
    ("n4_panic.mp3", "Warning. Containment breach in Pirate Cove. High-velocity motion detected in left corridor. Drop monitor. Seal left blast door immediately. Press Q.", "+6%", "-3Hz", PA_VOICE),
    ("n4_relief_0.mp3", "Impact confirmed on left blast door. Two percent backup power lost. Containment breach temporarily deflected.", "-1%", "-2Hz", PA_VOICE),
    ("n4_relief_1.mp3", "Uh... okay, yeah, definitely not decommissioned. Once Foxy hits a closed door he stops pausing and tries both hallways, and around four A.M. he usually goes completely berserk.", "-1%", "-1Hz", VOICE),
    ("n4_relief_2.mp3", "Just keep your eyes on both doors until six A.M., alright? Good luck, technician.", "-2%", "-1Hz", VOICE),
    ("n4_rampage.mp3", "Critical alert. Zero four hundred hours. Unit Foxy entering uncontained dual-corridor rampage mode. Maintain blast door readiness.", "+4%", "-3Hz", PA_VOICE),
    ("n4_fail_0.mp3", "Critical breach on left blast door. Containment failed.", "+2%", "-3Hz", PA_VOICE),
    ("n4_fail_1.mp3", "Emergency protocol active. Seal doors immediately.", "+2%", "-3Hz", PA_VOICE),
    ("cheer_0.mp3", "Yaaay! Woo hoo!", "+16%", "+22Hz", "en-US-AnaNeural"),
    ("cheer_1.mp3", "Woo hoo! Yay! Yay!", "+18%", "+28Hz", "en-US-AnaNeural"),
    ("cheer_2.mp3", "Yeah! Yaaay! Woo!", "+14%", "+16Hz", "en-US-AnaNeural"),
]


def _save_wav(path: Path, samples: np.ndarray, sr: int = SR):
    x = np.asarray(samples, dtype=np.float64)
    peak = np.max(np.abs(x)) or 1.0
    x = np.clip(x / peak * 0.94, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _bandpass(x: np.ndarray, lo: float, hi: float, sr: int = SR, order: int = 3) -> np.ndarray:
    nyq = 0.5 * sr
    b, a = butter(order, [max(10.0, lo) / nyq, min(nyq - 50.0, hi) / nyq], btype="band")
    return filtfilt(b, a, x)


def _highpass(x: np.ndarray, cutoff: float, sr: int = SR, order: int = 2) -> np.ndarray:
    b, a = butter(order, cutoff / (0.5 * sr), btype="high")
    return filtfilt(b, a, x)


def _lowpass(x: np.ndarray, cutoff: float, sr: int = SR, order: int = 3) -> np.ndarray:
    b, a = butter(order, cutoff / (0.5 * sr), btype="low")
    return filtfilt(b, a, x)


def synth_door_close() -> np.ndarray:
    """Heavy industrial pneumatic blast shutter: hydraulic hiss + steel track slide + crisp deadbolt latch."""
    rng = np.random.default_rng(101)
    dur = 0.48
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    # 1. Pressurized pneumatic air release (high-mid hiss sweeping down)
    wn = rng.standard_normal(n)
    hiss = _bandpass(wn, 1400, 4800) * np.exp(-t * 9.0) * 0.35
    # 2. Metal track rail slide (saw-like mechanical motor hum 0.0..0.24s)
    slide_env = np.where(t < 0.24, np.sin(np.pi * t / 0.24), 0.0)
    motor = (np.sin(2 * np.pi * (165 - 45 * t) * t) + 0.5 * np.sin(2 * np.pi * 330 * t)) * slide_env * 0.28
    # 3. Sharp solid steel latch & hydraulic lock at t = 0.23s (tight, zero hollow boom!)
    t_hit = t - 0.23
    hit_mask = t_hit >= 0
    th = np.maximum(t_hit, 0.0)
    clack = np.where(
        hit_mask,
        np.exp(-th * 38.0) * (
            0.75 * np.sin(2 * np.pi * 520 * th)
            + 0.55 * np.sin(2 * np.pi * 1180 * th)
            + 0.40 * np.sin(2 * np.pi * 2340 * th)
        ) + np.exp(-th * 18.0) * 0.65 * np.sin(2 * np.pi * (95 * np.exp(-th * 8.0) + 48) * th),
        0.0,
    )
    bolt_noise = np.where(hit_mask, np.exp(-th * 45.0), 0.0) * _bandpass(wn, 800, 3800) * 0.65
    # 4. Secondary locking pin click at t = 0.33s
    t_pin = np.maximum(t - 0.33, 0.0)
    pin = np.where(t >= 0.33, np.exp(-t_pin * 65.0) * np.sin(2 * np.pi * 1850 * t_pin) * 0.35, 0.0)
    return np.tanh((hiss + motor + clack + bolt_noise + pin) * 1.4)


def synth_door_open() -> np.ndarray:
    """Pneumatic unlatch click + upward servo whine + pressurized air vent."""
    rng = np.random.default_rng(102)
    dur = 0.36
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wn = rng.standard_normal(n)
    unlatch = np.exp(-t * 55.0) * np.sin(2 * np.pi * 1650 * t) * 0.55
    servo_env = np.where((t > 0.04) & (t < 0.30), np.sin(np.pi * (t - 0.04) / 0.26), 0.0)
    servo = (np.sin(2 * np.pi * (140 + 180 * t) * t) * 0.28 + 0.14 * np.sin(2 * np.pi * (280 + 360 * t) * t)) * servo_env
    air = _highpass(wn, 2200) * np.exp(-t * 7.5) * 0.42
    return np.tanh((unlatch + servo + air) * 1.2)


def synth_foxy_bang() -> np.ndarray:
    """Violent hollow sheet-metal door pounding (3 heavy hook/fist slams + door rattle + sprint retreat)."""
    rng = np.random.default_rng(103)
    dur = 1.95
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros(n, dtype=np.float64)
    wn = rng.standard_normal(n)

    # Three ferocious staggered impacts against hollow steel blast door
    impacts = [(0.02, 1.0), (0.31, 0.92), (0.63, 0.85)]
    # Inharmonic sheet-metal plate modes (gives unmistakable "BANGING ON A METAL DOOR!" sound)
    plate_modes = [(148.0, 11.0, 0.55), (231.0, 9.5, 0.48), (376.0, 8.0, 0.40),
                   (589.0, 12.0, 0.32), (912.0, 16.0, 0.24), (1420.0, 22.0, 0.18)]
    for onset, amp in impacts:
        dt = t - onset
        m = dt >= 0
        th = np.maximum(dt, 0.0)
        # Sharp metallic impact transient + hollow chest punch
        punch = np.sin(2 * np.pi * (130 * np.exp(-th * 16.0) + 52) * th) * np.exp(-th * 10.5) * 0.85
        plate = np.zeros(n, dtype=np.float64)
        for freq, dec, w in plate_modes:
            # Slight pitch bend on hard hit
            f_inst = freq * (1.0 + 0.06 * np.exp(-th * 35.0))
            plate += w * np.sin(2 * np.pi * f_inst * th) * np.exp(-th * dec)
        # Rattling loose door frame chatter (modulated filtered noise bursts)
        rattle_mod = 0.5 + 0.5 * np.sin(2 * np.pi * 34.0 * th)
        rattle = _bandpass(wn, 600, 3200) * np.exp(-th * 7.5) * rattle_mod * 0.72
        # Metallic hook scrape right on impact
        scrape = _bandpass(wn, 2200, 5600) * np.exp(-th * 28.0) * 0.55
        out += np.where(m, amp * (punch + plate + rattle + scrape), 0.0)

    # Receding angry metal footsteps running back down the hallway (0.98s .. 1.82s)
    for k, step_t in enumerate([1.00, 1.21, 1.42, 1.64]):
        dt = t - step_t
        m = dt >= 0
        th = np.maximum(dt, 0.0)
        fade = 0.38 * (0.68 ** k)
        step = (np.sin(2 * np.pi * 88 * np.exp(-th * 18.0) * th) * np.exp(-th * 22.0)
                + _bandpass(wn, 700, 2200) * np.exp(-th * 35.0) * 0.5)
        out += np.where(m, fade * step, 0.0)

    return np.tanh(out * 1.45)


def synth_door_knock() -> np.ndarray:
    """Creepy hollow steel knuckle rap (two deliberate slow taps)."""
    rng = np.random.default_rng(104)
    dur = 0.72
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wn = rng.standard_normal(n)
    out = np.zeros(n, dtype=np.float64)
    for onset, amp in [(0.02, 0.9), (0.31, 1.0)]:
        dt = t - onset
        m = dt >= 0
        th = np.maximum(dt, 0.0)
        tap = (np.sin(2 * np.pi * 290 * th) * np.exp(-th * 28.0) * 0.7
               + np.sin(2 * np.pi * 470 * th) * np.exp(-th * 32.0) * 0.5
               + np.sin(2 * np.pi * 860 * th) * np.exp(-th * 45.0) * 0.3
               + _bandpass(wn, 900, 2600) * np.exp(-th * 50.0) * 0.4)
        out += np.where(m, amp * tap, 0.0)
    return np.tanh(out * 1.3)


def synth_jumpscare() -> np.ndarray:
    """Terrifying multi-layered FNaF robotic shriek: FM vocal scream + dissonant metallic crunch + sub slam."""
    rng = np.random.default_rng(666)
    dur = 1.45
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wn = rng.standard_normal(n)

    # Sharp immediate attack, full roar for 0.95s, jagged decay to 1.45s
    env = np.minimum(1.0, t / 0.014) * np.where(t < 0.92, 1.0, np.exp(-(t - 0.92) * 5.2))
    # Glitchy mechanical stutter LFO (classic FNaF shriek modulation ~26-38 Hz)
    stutter = 0.72 + 0.28 * np.sign(np.sin(2 * np.pi * (28.0 + 9.0 * np.sin(2 * np.pi * 4.5 * t)) * t))

    # Layer 1: Harsh FM metallic vocal shriek (piercing 620 Hz -> 940 Hz -> 520 Hz + tritone 890 Hz)
    mod1 = 210.0 * np.sin(2 * np.pi * (47.0 + 18.0 * t) * t)
    f1 = 680.0 + 260.0 * np.sin(2 * np.pi * 2.2 * t) - 180.0 * t
    ph1 = 2 * np.pi * np.cumsum(f1 + mod1) / SR
    screech1 = np.tanh(np.sin(ph1) * 4.5)

    mod2 = 340.0 * np.sin(2 * np.pi * 73.0 * t)
    f2 = 1040.0 - 290.0 * t + 140.0 * np.sin(2 * np.pi * 6.5 * t)
    ph2 = 2 * np.pi * np.cumsum(f2 + mod2) / SR
    screech2 = np.tanh(np.sin(ph2) * 5.0)

    # Layer 2: Dissonant high metallic scream harmonics (1.8 kHz - 3.6 kHz formant roar)
    roar_noise = _bandpass(wn, 1100, 3900, order=2) * 1.6
    # Layer 3: Gut-punch sub-bass shockwave impact + growl
    sub_hit = np.sin(2 * np.pi * (145.0 * np.exp(-t * 9.0) + 46.0) * t) * np.exp(-t * 2.4) * 1.15
    growl = np.tanh(np.sin(2 * np.pi * (112.0 - 25.0 * t) * t + 3.0 * np.sin(2 * np.pi * 39.0 * t)) * 3.5) * 0.65

    raw = (0.85 * screech1 + 0.72 * screech2 + 0.90 * roar_noise + 0.70 * growl) * stutter + sub_hit
    # Heavy aggressive distortion + presence EQ
    distorted = np.tanh(raw * 2.8) * env
    return _lowpass(distorted, 7200)


def synth_six_am_chime() -> np.ndarray:
    """Nostalgic wooden grandfather clock Westminster tubular chimes in F major."""
    rng = np.random.default_rng(600)
    dur = 7.4
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wn = rng.standard_normal(n)
    out = np.zeros(n, dtype=np.float64)

    # Classic F-major Westminster chime melody: A4 F4 G4 C4 (pause) C4 G4 A4 F4
    melody = [
        (0.14, 440.00, 0.95),
        (0.84, 349.23, 0.92),
        (1.54, 392.00, 0.94),
        (2.24, 261.63, 1.00),
        (3.32, 261.63, 0.94),
        (4.02, 392.00, 0.96),
        (4.72, 440.00, 0.98),
        (5.42, 349.23, 1.05),
    ]
    # Real tubular Westminster chime rod modal partials: (ratio, amp, decay_rate)
    partials = [
        (0.500, 0.24, 0.68),
        (1.000, 1.00, 0.82),
        (1.0012, 0.42, 0.88),
        (2.000, 0.38, 1.42),
        (2.756, 0.19, 2.35),
        (3.004, 0.15, 2.85),
        (4.070, 0.10, 4.50),
        (5.404, 0.055, 7.00),
    ]
    hammer_noise = _bandpass(wn, 260, 1200, order=2)

    for onset, f0, vel in melody:
        dt = t - onset
        m = dt >= 0
        th = np.maximum(dt, 0.0)
        atk = np.minimum(1.0, th / 0.011)
        bell = np.zeros(n, dtype=np.float64)
        for ratio, amp, dec in partials:
            freq = f0 * ratio
            if freq < SR * 0.45:
                bell += amp * np.sin(2 * np.pi * freq * th) * np.exp(-th * dec)
        # Soft felt mallet strike inside a wooden grandfather clock cabinet
        mallet = np.exp(-th * 55.0) * (hammer_noise * 0.34 + 0.22 * np.sin(2 * np.pi * 165.0 * th))
        out += np.where(m, vel * (bell * atk + mallet), 0.0)

    # Subtle nostalgic mechanical clock-flip tick at t = 2.45s
    dt_c = np.maximum(t - 2.45, 0.0)
    out += np.where(t >= 2.45, np.exp(-dt_c * 85.0) * _bandpass(wn, 1200, 3200, order=2) * 0.18, 0.0)

    # Warm empty-pizzeria wooden hall early reflections + vintage warmth
    wet = out.copy()
    for d_ms, decay in [(42, 0.30), (96, 0.22), (174, 0.16), (275, 0.11), (410, 0.07)]:
        sh = int(d_ms * SR / 1000)
        wet[sh:] += out[:-sh] * decay
    wet = _lowpass(wet, 4600)
    fade = np.linspace(1.0, 0.0, int(0.65 * SR))
    wet[-len(fade):] *= fade
    return np.tanh(wet * 1.05)


def synth_six_am_cheer() -> np.ndarray:
    """Energetic pizzeria 6 AM children's cheering crowd + applause + birthday party horn."""
    rng = np.random.default_rng(601)
    dur = 3.5
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    wn = rng.standard_normal(n)
    out = np.zeros(n, dtype=np.float64)

    # 1. Sixteen excited children yelling "YAAAAY!!" together (harmonic formant vocal crowd)
    for k in range(16):
        onset = float(rng.uniform(0.02, 0.38))
        vdur = float(rng.uniform(1.15, 2.05))
        f_base = float(rng.uniform(370.0, 620.0))
        vib_f = float(rng.uniform(5.2, 7.6))
        dt = t - onset
        m = (dt >= 0) & (dt <= vdur)
        th = np.clip(dt, 0.0, vdur)
        frac = th / max(vdur, 0.01)
        # Excitement pitch arc: joyful upward scoop then exuberant sustain/lift
        f_inst = f_base * (0.88 + 0.26 * np.sin(np.pi * np.power(frac, 0.65)) + 0.025 * np.sin(2 * np.pi * vib_f * th))
        ph = 2 * np.pi * np.cumsum(f_inst) / SR
        # Bright glottal pulse train (rich harmonics for kid voice)
        voice = (
            0.55 * np.sin(ph)
            + 0.42 * np.sin(2 * ph)
            + 0.30 * np.sin(3 * ph)
            + 0.20 * np.sin(4 * ph)
            + 0.12 * np.sin(5 * ph)
        )
        env = np.minimum(1.0, th / 0.09) * np.exp(-np.maximum(0.0, th - vdur * 0.42) * 2.4)
        # Open happy "AE -> EE" vowel resonance via summed narrow bandpass formants
        v_raw = np.where(m, voice * env, 0.0)
        f1 = _bandpass(v_raw, 620, 1050, order=2) * 0.90
        f2 = _bandpass(v_raw, 1850, 2750, order=2) * 1.10
        f3 = _bandpass(v_raw, 2800, 3800, order=2) * 0.45
        out += (f1 + f2 + f3) * float(rng.uniform(0.14, 0.24))

    # 2. Enthusiastic burst of 220 staggered handclaps across the party room
    clap_src = _bandpass(wn, 900, 3600, order=2)
    for _ in range(220):
        c0 = float(rng.beta(1.5, 2.8) * 2.75 + 0.04)
        amp = float(rng.uniform(0.08, 0.28)) * (1.0 - 0.55 * (c0 / 3.0))
        dt = t - c0
        m = (dt >= 0) & (dt < 0.045)
        th = np.maximum(dt, 0.0)
        # Double-slap palm transient
        clap = np.exp(-th * 85.0) + 0.45 * np.exp(-np.maximum(dt - 0.011, 0.0) * 95.0) * (dt >= 0.011)
        out += np.where(m, amp * clap * clap_src, 0.0)

    # 3. Nostalgic birthday party-horn / kazoo celebration burst (0.16s .. 1.05s)
    dt_h = t - 0.16
    mh = (dt_h >= 0) & (dt_h <= 0.92)
    th = np.clip(dt_h, 0.0, 0.92)
    fh = 523.25 * (0.94 + 0.28 * np.minimum(1.0, th / 0.18) + 0.02 * np.sin(2 * np.pi * 24.0 * th))
    ph_h = 2 * np.pi * np.cumsum(fh) / SR
    horn = np.tanh((np.sin(ph_h) + 0.65 * np.sin(2 * ph_h) + 0.45 * np.sin(3 * ph_h)) * 2.2)
    horn = _bandpass(horn, 700, 3400, order=2)
    h_env = np.minimum(1.0, th / 0.04) * np.exp(-np.maximum(0.0, th - 0.42) * 4.8)
    out += np.where(mh, horn * h_env * 0.22, 0.0)

    # Warm pizzeria room ambience + fade out
    wet = out.copy()
    for d_ms, decay in [(32, 0.28), (74, 0.20), (132, 0.14), (210, 0.09)]:
        sh = int(d_ms * SR / 1000)
        wet[sh:] += out[:-sh] * decay
    wet = _bandpass(wet, 240, 6200, order=2)
    fade = np.linspace(1.0, 0.0, int(0.55 * SR))
    wet[-len(fade):] *= fade
    return np.tanh(wet * 1.25)


async def generate_voices():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, text, rate, pitch, voice in VOICE_CLIPS:
        dest = OUT_DIR / fname
        for attempt in range(1, 4):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                await comm.save(str(dest))
                if dest.stat().st_size > 10_000:
                    print(f"  voice OK: {fname:18s} ({dest.stat().st_size / 1024:5.1f} KB, {voice})", flush=True)
                    break
            except Exception as exc:
                print(f"  retry {attempt} {fname}: {exc}", flush=True)
                await asyncio.sleep(1.5 * attempt)


def generate_sfx():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sfx_map = {
        "door_close.wav": synth_door_close(),
        "door_open.wav": synth_door_open(),
        "foxy_bang.wav": synth_foxy_bang(),
        "door_knock.wav": synth_door_knock(),
        "jumpscare.wav": synth_jumpscare(),
        "six_am_chime.wav": synth_six_am_chime(),
        "six_am_cheer.wav": synth_six_am_cheer(),
    }
    for fname, arr in sfx_map.items():
        dest = OUT_DIR / fname
        _save_wav(dest, arr)
        print(f"  sfx   OK: {fname:18s} ({dest.stat().st_size / 1024:5.1f} KB, {len(arr)/SR:.2f}s)")


def main():
    print("Synthesizing studio DSP horror SFX WAVs...")
    generate_sfx()
    print(f"Generating neural Phone Guy voice clips ({VOICE})...")
    asyncio.run(generate_voices())
    print(f"Done. Assets written to {OUT_DIR}")


if __name__ == "__main__":
    main()
