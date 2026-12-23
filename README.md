# mote

Calm particles for a spare terminal pane. Something slow to look at while you think, or while an agent works.

```sh
cargo install --path .
mote
mote --pattern waves --colours ocean --density 2
mote --sound
```

`mote --help` lists every option.

## Keys

| Key | Action |
| --- | --- |
| `p` / `P` | Next / previous pattern |
| `c` / `C` | Next / previous colours |
| `↑` / `↓` | Speed |
| `→` / `←` | Density |
| `s` | React to system sound |
| `space` | Pause |
| Hold `p` or `c` | Open a menu: arrows to preview, `Enter` to keep, `Esc` to go back |
| `?` | Show the keys |
| `q` or `Esc` | Quit |

**Patterns:** flow, drift, orbit, waves, rain, fireflies, ripples, helix, borealis, breathe, lanterns

**Spectrogram patterns:** waterfall, halo, ridges, reeds. These draw the sound itself, coloured by loudness. With sound off, they show slow, made-up shapes.

**Morphing patterns:** eddies, river, chladni, mandala, harmonograph. These never stop evolving, and the balance of low and high pitches steers them. Bass brings out broad shapes and treble brings out fine ones.

**Black hole:** a glowing disk whose light bends around the hole. Sound falls in from the rim, brightening it on the way.

**Incense:** a thread of smoke that breaks into curls. Loud moments leave the stick as brighter smoke and ride up with it.

**Colours:** aurora, ocean, dusk, ember, forest, sakura, sand, moon, garnet, nebula, patina, rainbow, peacock, reef, vapour

## Sound

With `--sound` or `s`, music makes the particles shimmer. The sound is split into 24 bands, and each particle glints when its own part of that range is playing. Quiet passages thin the particles out and loud ones fill the pane back up, compared with the last minute or so of music. Sound never changes the speed. Without music, everything dims but keeps moving. Audio is analysed in memory, and never recorded or sent anywhere.

This needs macOS 14.6 or later. macOS asks permission on behalf of your terminal app the first time. If it's refused, mote only hears silence. You can change it in System Settings under Privacy & Security, Screen & System Audio Recording.

The terminal app also has to declare that it captures system audio. Rex does. Ghostty and iTerm don't seem to, so sound may not work there.

If your output device is also a microphone, as some USB headsets are, mote can't listen to it.

## Terminal

Needs truecolour and a font with braille characters. The hold menus also need a terminal that reports key releases (the kitty keyboard protocol), such as Rex. Trails fade towards black, so a dark background looks best.
