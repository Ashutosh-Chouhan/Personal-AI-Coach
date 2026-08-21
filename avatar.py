"""An animated face for the coach.

Pure CSS on a handful of divs — no video, no sprite sheet, no model. It costs
nothing at runtime, which matters because the GPU budget belongs to the LLM.

The face is built the way the Emo desktop robots are: two glowing eyes and two
eyebrows on a dark screen. Eyebrows do most of the acting. A single raised brow
reads as "I don't follow" far more clearly than any eye shape, and both brows up
with wide eyes reads as surprise. The eyes slide sideways while the student is
talking, which is what a listener's eyes actually do.

The face also travels. It normally sits docked in the top-right corner; when the
coach speaks it flies to the middle of the answer area, talks, and returns.

That motion has to be pure CSS, and the reason is worth writing down: Streamlit
only re-runs the script when the user interacts with it. While the answer audio
is playing, no re-run happens, so Python cannot move the avatar back afterwards.
Instead `render(..., stage=True, hold=n)` emits one keyframe animation that
covers the whole trip — out, hold for `n` seconds, back — and the browser plays
it unattended.
"""

from __future__ import annotations

from enum import Enum


class Mood(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    HAPPY = "happy"
    CONFUSED = "confused"
    SURPRISED = "surprised"
    SAD = "sad"
    NEUTRAL = "neutral"


CAPTIONS = {
    Mood.IDLE: "ready",
    Mood.LISTENING: "sun raha hoon…",
    Mood.THINKING: "soch raha hoon…",
    Mood.SPEAKING: "bol raha hoon…",
    Mood.HAPPY: "shabaash!",
    Mood.CONFUSED: "samajh nahi aaya",
    Mood.SURPRISED: "arre wah!",
    Mood.SAD: "koi baat nahi",
    Mood.NEUTRAL: "standing by",
}

# Face box, used both in CSS and in the fly-to-centre maths below.
_W, _H = 150, 108
_DOCK_TOP, _DOCK_RIGHT = "4.6rem", "1.4rem"
# Half the default Streamlit sidebar, so "centre" means centre of the answer
# area rather than centre of the window.
_SIDEBAR_HALF = "10rem"

_CSS = f"""
<style>
.emo-layer{{position:fixed;top:{_DOCK_TOP};right:{_DOCK_RIGHT};z-index:60;
  pointer-events:none;
  --dx:calc(-50vw + {_SIDEBAR_HALF} + {_DOCK_RIGHT} + {_W // 2}px);
  --dy:calc(50vh - {_DOCK_TOP} - {_H // 2 + 16}px)}}
.emo-unit{{display:flex;flex-direction:column;align-items:center;gap:.45rem;
  font-family:ui-sans-serif,system-ui,sans-serif;will-change:transform}}
.emo-face{{position:relative;width:{_W}px;height:{_H}px;border-radius:26px;
  background:radial-gradient(ellipse at 50% 22%,#1a2233,#0a0e17 72%);
  border:1px solid #223049;overflow:hidden;
  box-shadow:0 0 24px rgba(79,210,255,.13),inset 0 0 26px rgba(0,0,0,.7);
  animation:emo-bob 5s ease-in-out infinite;
  transition:border-color .3s ease}}
.emo-cap{{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;
  color:#6d7d99;white-space:nowrap}}

/* ---- eyes ---- */
.emo-eyes{{position:absolute;top:38px;left:0;right:0;
  display:flex;justify-content:center;gap:22px;
  transition:transform .32s cubic-bezier(.34,1.4,.64,1)}}
.emo-eye{{width:26px;height:32px;border-radius:13px;background:#4fd2ff;
  box-shadow:0 0 12px #4fd2ff,0 0 28px rgba(79,210,255,.45);
  transition:height .25s ease,transform .25s ease,border-radius .25s ease}}

/* ---- eyebrows: the part that actually carries the expression ---- */
.emo-brow{{position:absolute;top:22px;width:30px;height:5px;border-radius:3px;
  background:#4fd2ff;opacity:.92;
  box-shadow:0 0 8px rgba(79,210,255,.55);
  transition:transform .3s cubic-bezier(.34,1.3,.64,1),opacity .3s ease}}
.emo-brow-l{{left:29px}}
.emo-brow-r{{right:29px}}

/* ---- mouth: only some moods show one ---- */
.emo-mouth{{position:absolute;bottom:16px;left:50%;width:26px;height:3px;
  border-radius:3px;background:#4fd2ff;opacity:0;
  transform:translateX(-50%);transition:all .3s ease}}

@keyframes emo-bob{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-4px)}}}}
@keyframes emo-blink{{0%,92%,100%{{transform:scaleY(1)}}96%{{transform:scaleY(.08)}}}}
@keyframes emo-pulse{{0%,100%{{transform:scale(1);opacity:.55}}
  50%{{transform:scale(1.28);opacity:0}}}}
@keyframes emo-dot{{0%,80%,100%{{transform:translateY(0);opacity:.35}}
  40%{{transform:translateY(-6px);opacity:1}}}}
@keyframes emo-bar{{0%,100%{{height:5px}}50%{{height:20px}}}}
@keyframes emo-glance{{0%,100%{{transform:translateX(-7px)}}
  50%{{transform:translateX(7px)}}}}
@keyframes emo-browtalk{{0%,100%{{transform:translateY(0)}}
  50%{{transform:translateY(-2.5px)}}}}
@keyframes emo-tilt{{0%,100%{{transform:rotate(-3.5deg)}}50%{{transform:rotate(2deg)}}}}

/* ---------- idle ---------- */
.emo-idle .emo-eye{{animation:emo-blink 4.2s infinite}}

/* ---------- listening: eyes slide aside, brows lift a little ---------- */
.emo-listening .emo-face{{border-color:#2f6d8a}}
.emo-listening .emo-eyes{{animation:emo-glance 3.4s ease-in-out infinite}}
.emo-listening .emo-eye{{height:36px;animation:emo-blink 6s infinite}}
.emo-listening .emo-brow{{transform:translateY(-4px)}}
.emo-ring{{position:absolute;inset:0;border-radius:26px;border:2px solid #4fd2ff;
  animation:emo-pulse 1.6s ease-out infinite}}

/* ---------- thinking: looks up and away, one brow cocked ---------- */
.emo-thinking .emo-eyes{{transform:translate(-6px,-5px)}}
.emo-thinking .emo-eye{{height:22px}}
.emo-thinking .emo-brow-l{{transform:translateY(-5px) rotate(-9deg)}}
.emo-thinking .emo-brow-r{{transform:translateY(1px) rotate(4deg)}}
.emo-dots{{position:absolute;bottom:12px;left:50%;transform:translateX(-50%);
  display:flex;gap:5px}}
.emo-dots i{{width:5px;height:5px;border-radius:50%;background:#4fd2ff;
  display:block;animation:emo-dot 1.1s infinite}}
.emo-dots i:nth-child(2){{animation-delay:.16s}}
.emo-dots i:nth-child(3){{animation-delay:.32s}}

/* ---------- speaking ---------- */
.emo-speaking .emo-eye{{height:28px;animation:emo-blink 5s infinite}}
.emo-speaking .emo-brow{{animation:emo-browtalk .7s ease-in-out infinite}}
.emo-speaking .emo-brow-r{{animation-delay:.12s}}
.emo-bars{{position:absolute;bottom:11px;left:50%;transform:translateX(-50%);
  display:flex;align-items:flex-end;gap:3px;height:20px}}
.emo-bars i{{width:4px;border-radius:2px;background:#4fd2ff;display:block;
  animation:emo-bar .62s ease-in-out infinite}}
.emo-bars i:nth-child(2){{animation-delay:.1s}}
.emo-bars i:nth-child(3){{animation-delay:.2s}}
.emo-bars i:nth-child(4){{animation-delay:.3s}}
.emo-bars i:nth-child(5){{animation-delay:.4s}}

/* ---------- happy: eyes arc, brows ride high ---------- */
.emo-happy .emo-face{{border-color:#2f7a52}}
.emo-happy .emo-eye{{height:14px;background:transparent;box-shadow:none;
  border-top:5px solid #7CF2A0;border-radius:50% 50% 0 0/100% 100% 0 0;
  filter:drop-shadow(0 0 7px #7CF2A0)}}
.emo-happy .emo-brow{{background:#7CF2A0;transform:translateY(-6px);
  box-shadow:0 0 8px rgba(124,242,160,.6)}}
.emo-happy .emo-brow-l{{transform:translateY(-6px) rotate(-8deg)}}
.emo-happy .emo-brow-r{{transform:translateY(-6px) rotate(8deg)}}
.emo-happy .emo-mouth{{opacity:.9;background:#7CF2A0;width:30px;height:8px;
  border-radius:0 0 16px 16px}}

/* ---------- confused: one brow way up, one down, head tilts ---------- */
.emo-confused .emo-face{{border-color:#8a6a2f;animation:emo-tilt 3s ease-in-out infinite}}
.emo-confused .emo-brow{{background:#FFC46B;box-shadow:0 0 8px rgba(255,196,107,.6)}}
.emo-confused .emo-brow-l{{transform:translateY(-9px) rotate(-16deg)}}
.emo-confused .emo-brow-r{{transform:translateY(3px) rotate(9deg)}}
.emo-confused .emo-eye{{background:#FFC46B;box-shadow:0 0 12px #FFC46B}}
.emo-confused .emo-eye-l{{height:20px}}
.emo-confused .emo-eye-r{{height:30px}}
.emo-confused .emo-mouth{{opacity:.85;background:#FFC46B;width:16px;
  transform:translateX(-50%) rotate(-12deg)}}

/* ---------- surprised ---------- */
.emo-surprised .emo-face{{animation:none}}
.emo-surprised .emo-eye{{height:34px;width:34px;border-radius:50%}}
.emo-surprised .emo-brow{{transform:translateY(-10px)}}
.emo-surprised .emo-mouth{{opacity:.85;width:14px;height:14px;border-radius:50%}}

/* ---------- sad: inner brow ends drop ---------- */
.emo-sad .emo-eye{{height:18px;background:#8fb6d9;box-shadow:0 0 8px #8fb6d9}}
.emo-sad .emo-brow{{background:#8fb6d9;box-shadow:none}}
.emo-sad .emo-brow-l{{transform:translateY(2px) rotate(13deg)}}
.emo-sad .emo-brow-r{{transform:translateY(2px) rotate(-13deg)}}
.emo-sad .emo-mouth{{opacity:.7;background:#8fb6d9;width:20px;height:7px;
  border-radius:16px 16px 0 0}}

/* ---------- neutral ---------- */
.emo-neutral .emo-face{{animation:none}}
.emo-neutral .emo-eye{{height:8px;background:#8fa4c4;box-shadow:none}}
.emo-neutral .emo-brow{{background:#8fa4c4;box-shadow:none;opacity:.5}}

/* ---------- the trip to centre stage and back ---------- */
/* One shot: out, hold, back. Ends exactly where it started, so the next
   Streamlit re-run finds the avatar docked again with nothing to undo. */
@keyframes emo-fly{{
  0%{{transform:translate(0,0) scale(1)}}
  12%{{transform:translate(var(--dx),var(--dy)) scale(1.75)}}
  88%{{transform:translate(var(--dx),var(--dy)) scale(1.75)}}
  100%{{transform:translate(0,0) scale(1)}}
}}
@keyframes emo-spotlight{{
  0%,100%{{opacity:0}}
  12%,88%{{opacity:1}}
}}
.emo-stage .emo-unit{{animation:emo-fly var(--total) cubic-bezier(.5,.05,.3,1) both}}
.emo-stage .emo-face{{box-shadow:0 0 40px rgba(79,210,255,.4),
  inset 0 0 26px rgba(0,0,0,.7)}}
.emo-spot{{position:fixed;inset:0;z-index:-1;pointer-events:none;
  background:radial-gradient(circle at calc(50% - {_SIDEBAR_HALF} / 2) 50%,
    rgba(8,12,20,.55),transparent 55%);
  animation:emo-spotlight var(--total) ease both}}

@media (prefers-reduced-motion:reduce){{
  .emo-face,.emo-eyes,.emo-eye,.emo-brow,.emo-unit{{animation:none!important}}
}}
</style>
"""

_TRAVEL_SECONDS = 1.4  # the out-and-back portion of the fly animation


def render(
    mood: Mood | str = Mood.IDLE,
    *,
    stage: bool = False,
    hold: float = 4.0,
) -> str:
    """Return the avatar as a standalone HTML fragment for `st.html`.

    `stage=True` sends the face to the centre of the answer area for `hold`
    seconds before it returns to its corner. Pass the length of the audio that
    is about to play — `voice.estimate_duration` gets close enough.
    """
    mood = Mood(mood)

    extras = ""
    if mood is Mood.LISTENING:
        extras = '<span class="emo-ring"></span>'
    elif mood is Mood.THINKING:
        extras = '<span class="emo-dots"><i></i><i></i><i></i></span>'
    elif mood is Mood.SPEAKING:
        extras = '<span class="emo-bars"><i></i><i></i><i></i><i></i><i></i></span>'

    classes = f"emo-layer emo-{mood.value}"
    style = ""
    spotlight = ""
    if stage:
        total = max(hold, 1.0) + _TRAVEL_SECONDS
        classes += " emo-stage"
        style = f' style="--total:{total:.1f}s"'
        spotlight = '<span class="emo-spot"></span>'

    return (
        f"{_CSS}"
        f'<div class="{classes}"{style}>{spotlight}'
        f'<div class="emo-unit">'
        f'<div class="emo-face">'
        f'<span class="emo-brow emo-brow-l"></span>'
        f'<span class="emo-brow emo-brow-r"></span>'
        f'<span class="emo-eyes">'
        f'<span class="emo-eye emo-eye-l"></span>'
        f'<span class="emo-eye emo-eye-r"></span>'
        f"</span>"
        f'<span class="emo-mouth"></span>{extras}'
        f"</div>"
        f'<div class="emo-cap">{CAPTIONS[mood]}</div>'
        f"</div></div>"
    )
