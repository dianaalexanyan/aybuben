# Aybuben · այբուբեն

Write Armenian letters in the air, as if on foggy glass. A small neural network reads them in the browser, and you can teach it your own handwriting.

![Writing on foggy glass](docs/writing.png)

**[Try it](https://dianaalexanyan.github.io/aybuben/)** with a camera, a mouse or a finger on the screen.

Point with one finger to draw and open your hand to lift the pen. A letter is read about a second after you lift the pen or hold still. In camera mode the page loads the hand model from a CDN. The camera picture and your letters stay in the browser.

## The problem: no data

There are datasets of Armenian handwriting on paper, but I found none of letters drawn with a finger in the air. So the training data is made from scratch:

1. **Skeletons.** `train/skeletons.py` takes the 38 capitals from nine open fonts and reduces each letter to its centre line, the path a finger would follow.
2. **A shaky hand.** `train/augment.py` bends, slants and stretches the skeletons, adds tremor, cuts corners, skips serifs, and sometimes joins two strokes when the pen was not lifted.
3. **Network.** Three convolution layers and two dense ones, about 180,000 weights, trained in PyTorch on 304,000 generated letters. The weights are stored as 8-bit integers, and `net.js` runs them with no libraries.

## Does it work?

The honest test is letter shapes that the network has never seen. Two fonts, Google Sans and Iosevka Charon, were kept out of training:

| Test, 15,200 generated letters each | First guess | In the first three |
|---|---|---|
| Fonts never seen | 93.2% | 99.3% |
| Fonts seen, new distortions | 99.8% | 100% |

The version on the page is then trained on all nine fonts.

The most common mistakes on unseen fonts are Ջ read as Զ and Հ read as Յ or Լ. Those letters really do change shape from one design to another.

**These numbers are for generated letters, not for real people.** To measure real writing, write some words on the page, press "Download my letters" and run:

```sh
npm run score -- my-letters.json
```

In word mode the page knows which letter was asked for, so every letter that was read correctly is saved with its answer. Letters that you correct are saved too, but failed tries that you do not label are not, so the score is a little optimistic.

An early version read Ռ as Ո in 43% of cases. The network was not to blame: cleaning the skeletons had cut off the short tail that tells the two letters apart.

## Teaching it your handwriting

Correct a letter once, and the page remembers it. It compares the inner representation of a new drawing with the letters you taught, and close matches vote for your answer. This needs no retraining and works from a single example.

## The pen gesture

The first version drew while you pinched your thumb and index finger. It worked badly: the fingers cover each other, and the hand tracker often loses the hand. On 3D images of hands it found almost every pointing hand, but few pinching ones. `gesture.js` now looks at how far the index finger reaches compared with the middle finger, in 3D, so a finger aimed at the camera also counts.

## Train it yourself

```sh
pip install -r train/requirements.txt
python train/train.py            # measure on unseen fonts
python train/train.py --final    # train on all fonts and write model.js
```

This takes about 7 minutes per run on two CPU cores. `train/skeletons.json` is included. To rebuild it, run `python train/skeletons.py FOLDER` on a folder with TTF fonts.

## Limits

- Capitals only. The ligature և has no capital form, so there are 38 letters.
- Letter shapes come from fonts. Cursive habits from school may look different.

## Roadmap

- [ ] Collect letters from real people and measure accuracy on them
- [ ] Fine-tune on that data and compare
- [ ] Lowercase letters

## License

MIT. The skeletons are derived from DejaVu Sans, DejaVu Sans Mono, DejaVu Serif, FreeSans, FreeSerif, Google Sans, Iosevka Charon, Noto Sans Armenian and Noto Serif Armenian. Google Sans, used on the page, is under the SIL Open Font License. MediaPipe Hands is loaded from npm under Apache 2.0.
