# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Guitarists who want to practise along with real songs. The plan is to release the app publicly, so assume people
other than its author, who install it themselves.

They use the player at a laptop with a guitar in hand, reaching for the keyboard between takes.

## Product Purpose

Split a song into two stems, the guitar and the rest of the mix, so a guitarist can practise with it. All of these
are main jobs:

- Learn parts by ear: solo the guitar, slow it down, loop short sections.
- Play along: mute the guitar and play over the rest of the mix.
- Export stems and use them in another app.

## Positioning

Everything runs on the user's own computer, with no accounts, and songs are not uploaded to anyone else's server.

## Operating Context

Upload a song, wait a few minutes while it is separated, then practise in the player. Jobs run one at a time.
Songs and stems are kept until you delete them (`[jobs] ttl_hours = 0`). Distribution is self-install: each person runs their own
copy (natively on a Mac, or with Docker elsewhere).

## Capabilities and Constraints

- Input: MP3, WAV, FLAC or M4A, up to 100 MB and 10 minutes.
- Player: a guitar On / Off / Only switch and a volume slider per stem; 50–100 % speed without pitch change; A–B loop;
  keyboard shortcuts for all practice actions; speed, mix and loop remembered per song.
- Output: each stem as WAV or MP3, or all of them as a zip.
- Guitar only: the guitar and the rest of the mix. Ukulele, the acoustic/electric split, HQ, vocal pre-clean and
  SAM Audio were rejected by ear and removed (DECISIONS D48).
- One model, becruily's Mel-Band RoFormer guitar model. Its license is not confirmed (`MODELS.md`); settle that
  before a public release.
- On an M5 MacBook Air, separation took about 1.5 times the clip's length (measured on 30 seconds of a song).
  Speed on other hardware is unmeasured.
- Open: the project's own license, and how a new user installs it without developer tools.

## Brand Commitments

Name: Woodshed (the app; packages and the Docker image are still `guitar-isolator`). The name has not been
checked against trademarks or existing products.

## Evidence on Hand

No testimonials, user counts, quality benchmarks or published demos. Don't invent any. Separation quality has only
been judged by the author's ear.

## Product Principles

1. The player serves someone whose hands are on a guitar: common actions take one keypress.
2. Songs stay on the user's machine.
3. Do guitar well before adding instruments or options; quality is judged by ear.
4. Say what the machine is doing and how long it may take; never claim unmeasured quality or speed.

## Accessibility & Inclusion

WCAG 2.2 AA.
