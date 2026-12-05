# JazzStandards data

`JazzStandards.json` is the chord dataset from
[mikeoliphant/JazzStandards](https://github.com/mikeoliphant/JazzStandards),
which in turn is derived from the iReal Pro database.

- Source URL: https://raw.githubusercontent.com/mikeoliphant/JazzStandards/main/JazzStandards.json
- Retrieved: 2026-12-05
- SHA-256: `27c4c843bb003ac92595cf6d64374737854794c5102ed7cb6293c5ea51b039b0`
- Shape: JSON array of 1,382 standards, each with `Title`, `Composer`, optional `Key`,
  `Rhythm`, `TimeSignature`, and a list of `Sections`. Each section has a `Label`,
  a `MainSegment.Chords` string, and optionally `Endings`.

Run `prepare_jazz_standards.py --download` to re-fetch the source file.

Chords are written in iReal Pro syntax: bars are separated by `|`, multiple chords in
a bar by `,`, and parenthesized chords are alternative voicings/substitutions.
`prepare_jazz_standards.py` strips those alternatives and bass notes before training.
