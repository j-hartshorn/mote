<div align="center">

# · m o t e ·

**a little weather for your terminal**

<img src="assets/black-hole.gif" alt="A black hole drawn in glowing terminal dots, its disk bent into an arch by gravity" width="768">

</div>

Coding involves a lot of waiting. For builds, for agents, for the thought you nearly had.

mote fills a spare pane with something slow to look at while you do. Put some music on and it listens too.

```sh
cargo install --git https://github.com/j-hartshorn/mote
mote
```

## Things to stare at

| | | | |
| :-: | :-: | :-: | :-: |
| <img src="assets/chladni.gif" alt="chladni pattern" width="200"> | <img src="assets/incense.gif" alt="incense pattern" width="200"> | <img src="assets/ridges.gif" alt="ridges pattern" width="200"> | <img src="assets/river.gif" alt="river pattern" width="200"> |
| **chladni**<br>sand on a singing plate | **incense**<br>smoke, minus the smell | **ridges**<br>your music as mountains | **river**<br>going nowhere, nicely |
| <img src="assets/flow.gif" alt="flow pattern" width="200"> | <img src="assets/mandala.gif" alt="mandala pattern" width="200"> | <img src="assets/borealis.gif" alt="borealis pattern" width="200"> | <img src="assets/waterfall.gif" alt="waterfall pattern" width="200"> |
| **flow**<br>ribbons on a slow current | **mandala**<br>the plate, but round | **borealis**<br>no flight to Tromsø needed | **waterfall**<br>a spectrogram, falling |

Also: `drift` `orbit` `waves` `rain` `fireflies` `ripples` `helix` `breathe` `lanterns` `halo` `reeds` `eddies` `harmonograph` `black-hole` `black-hole-orbit` `lorenz`

And fifteen palettes to pour over them:

<img src="assets/palettes.png" alt="The fifteen colour palettes" width="806">

## Some good places to start

```sh
mote -p black-hole -c ember            # gargantuan
mote -p chladni -c vapour --sound      # physics lesson, 1986
mote -p incense -c moon                # deep breath
mote -p ridges -c moon --sound         # unknown pleasures
mote -p rain -c forest -d 2 -s 2       # barely there
```

## Keys

| | |
| --- | --- |
| `p` `c` | next pattern, next colours (`shift` to go back) |
| hold `p` or `c` | pick from a menu |
| `↑` `↓` | speed |
| `←` `→` | density |
| `s` | listen to the music |
| `space` | hold still |
| `?` | show the keys |
| `q` | back to work |

## It listens

Press `s` and mote hears whatever your Mac is playing. No Spotify login, just one permission prompt from macOS. Every particle has its own pitch and glints when it's played. Quiet verses thin out, choruses fill back up. It never speeds up or flashes to the beat, because you're supposed to be concentrating.

Sound is analysed in memory and goes nowhere else.

<details>
<summary><b>It isn't listening</b></summary>
<br>

- Listening needs macOS 14.6 or later. Everything else works without it.
- macOS asks for permission the first time. If you said no, change it in System Settings > Privacy & Security > Screen & System Audio Recording.
- Your terminal app has to declare that it captures system audio. [Rex](https://www.superlogical.com/rex/docs) does. Ghostty and iTerm don't seem to.
- If your output device is also a microphone, as some USB headsets are, mote can't tap it.

</details>

## Under the hood

- **Everything is braille.** Each character cell is a 2×4 grid of dots, so a terminal has more pixels than you'd think.
- **The black hole is (mostly) real.** Every particle orbits a flat disk. The arch is what's left after its light bends around the hole, using [Poutanen's approximation](https://arxiv.org/abs/1909.05732) checked against traced rays. `black-hole-orbit` drifts through every angle, from face on to nearly edge on, and takes about two days to repeat.
- **The sand never repeats itself.** Each figure blends sixteen vibrations, and each runs on a prime-number clock so they practically never line up the same way twice.
- **It's light.** Usually 2 to 5% of one core in a side pane, on an M4 Pro.

It needs Rust 1.88 or later to build, and has only been tried on macOS. It looks best in truecolour on a dark background. Hold-for-menu needs a terminal that supports the kitty keyboard protocol.

<div align="center">
<br>

*made for looking at, not for getting anything done*

[MIT](LICENSE)

</div>
