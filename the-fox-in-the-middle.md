![The Fox in the Middle](docs/steer/cover.jpg)

# The Fox in the Middle

*A story about a painting, a model, and a fox who changed*

---

> *A note before we start.* “Grown-ups love figures,” says *The Little Prince*. So in this story, the grown-ups are the readers who want numbers. There are numbers for them too. A warning: near the end, it turns unnecessarily poetic.

## I. The painting that was only glue

This is the story of how I went looking for a fox inside a model.

Once, I began a painting of a forest, and I could not finish it.

My children finished it for me. They gave it a fox, a wolf, a butterfly, a snake, a bat, a lizard on fire, and pompoms. A great many pompoms.

![the painting](painting/les-final.jpg)

I showed my masterpiece to the grown-ups.

They said: *It is just a lot of glue.*

But I wanted to see the forest alive.

## II. The model in the computer

So I showed it to a model, a program that makes videos.

The model lives in a computer, on one graphics card, the kind people buy for games. The card has 16 gigabytes of memory. The model is five billion numbers. They fill about five of those gigabytes. It is called Wan.

![the model](docs/steer/f-model.jpg)

*The model, as I will draw it from now on: thirty gold layers on one graphics card.*

I gave it my painting and one short sentence, the prompt. And the painting moved.

![the model makes the painting move](docs/steer/f0-alive.gif)

*Figure 1. Wan 2.2 (open weights, 5B), given the painting and a short prompt. Five seconds. The fox moves.*

Then I tried a small trick. I gave it the same painting again, shifted by a single pixel. No grown-up could ever see the difference. A different fox came out.

I had changed nothing you could see. The fox changed.

![three foxes](docs/steer/three-foxes-big.gif)

*Figure 2. Three copies of the same painting: one resized directly, one resized in two steps, one shifted by one pixel. They look the same. Same model, same random start. As the model works, three different foxes appear.*

So the fox was not in the paint. She was somewhere inside the model.

"What is essential is invisible to the eye," says the fox in the book. Here, it is somewhere in five billion numbers.

I decided to go and find her. **For some irrational reason, I very much wanted to know why she had changed.**

To find her, I had to know how the model looks at a picture.

## III. How the model works, drawn for the grown-ups

A model like this does not paint a video. It starts from noise and cleans it away, a little at every step, until a video is left.

![from noise to a video](docs/steer/f3a-steps.gif)

*Figure 3a. The model's guess after each of 40 steps. It has my painting to go by, so even its first guess looks like it.*

Here is one step, from the inside. The picture passes through thirty layers, one after another. Each layer does some arithmetic and changes the numbers a little. I left out the boring parts. There are a great many boring parts.

![inside one step](docs/steer/f3b-layers.png)

*Figure 3b. Inside one step, the picture passes through 30 layers. In every layer, the picture asks the words of the prompt.*

And where is my painting, in there? The model shrinks it to 640 by 480 pixels and cuts it into squares: 20 across, 15 down. Each square becomes a list of 3,072 numbers. That is all my painting is inside the model. Three hundred lists of numbers on a graphics card, passed from layer to layer. The fox is four of them.

![where my painting is](docs/steer/f-whereis.jpg)

*Figure 4. My painting, the way the model holds it: 300 squares, 3,072 numbers each, about 2 MB on a card that holds 16 GB.*

And in every layer, each of those squares asks the words of the prompt: *which of you is about me?* The grown-ups call this *cross-attention*.

And that gave me an idea. If every square asks the words, I can turn it around: I can pick a word, and see which squares ask about it. The model would draw me a map. And on it, I could look for the fox. Before I could ask why she changed, I had to find where the model looks for her.

![the question every square asks](docs/steer/f-xattn.jpg)

*Figure 4b. Every square asks the words. Turned around, one word gives a map. The map is still empty here.*

## IV. A square asks the words

I did not ask for the fox yet. I started with an easier word. If the model could not find the animals, it would never find the fox.

I wrote the word *animals* into the prompt. Then I looked inside the model while it was making the video, in one layer, the thirteenth. It did not object.

![a square asks the words](docs/steer/f-threads.jpg)

*Figure 5. One square on the fox and one in the forest, each with threads to the words of the prompt. To “animals”, the thread from the fox is eight times thicker.*

A square on the fox asks about *animals* eight times more than a square in the forest does. For the other words, only a little more.

Even for *forest*. The forest square asks about it no more than the fox does. The forest does not know it is a forest.

Nobody showed it which ones were animals. It had seen many animals before, in many videos. But never these ones, made of paint and glue by my children.

So the map works.

## V. Only in the middle

But that was one layer out of thirty. Perhaps the other layers see differently. So I looked at all of them, one after another.

![the word travels through the layers](docs/steer/f2-film.gif)

*Figure 6. The map of "animals", layer 0 to layer 29. The animals are outlined. The number is how well the map finds them: 0.5 is a coin toss, 1 is perfect.*

In the first layers, the word is almost everywhere.
From layer 7 to layer 15, it gathers on the animals.
Then it spreads out again.

Sometimes I wonder where the fox goes after that.

So if the fox is anywhere I can find her, she is in the middle.

## VI. Every name leads to the fox

In the middle, the word found the animals. But I had come for the fox. Could it tell which animal was which?

I asked for each animal by name. I wrote all four names into the prompt.

![four names through the layers](docs/steer/f4-film.gif)

*Figure 7. Four words, layer by layer. Each animal is outlined and named. Bright squares: where the model looks for the word.*

*Fox*, I said. In the middle, it showed me the fox. And the wolf beside her. It is a wolf, brown, because the little painter had no grey.
*Bat*, I said. The fox, and the wolf.
*Butterfly.* Mostly the same two. It found the butterfly only in layers 11 to 14.
*Snake.* It never found the snake. To be fair, it does not look much like a snake. Then again, the grown-ups once looked at a snake that had swallowed an elephant, and saw a hat.

The bat hangs in the top right corner. Even the word *bat* barely looked there.

The words found the animals. They hardly told them apart.

## VII. Grown-ups love figures

Pictures can fool the eye. So I counted.

The fox covers barely more than one square in a hundred. If a word did not care about her, she would get about one hundredth of its attention. That is her share.

![where the model looks for each word](docs/steer/f5-fox-share.png)

*Figure 8. Share of each word's attention on the fox (left) and on the wolf beside her (right), per layer. Dashed: the animal's share, by its size. Shaded: layers 7 to 15.*

The sky gives her about her share. The sky has no opinion about foxes.

At its highest, the word *fox* gives the fox six times her share. It gives the wolf even more. And the word *bat* gives the fox more than the word *fox* does.

I counted again. The bat is still winning.

Perhaps the fox and the wolf simply stand out? I asked once more, with no animals in the prompt at all. Only the forest, the pompoms, the trees, the sky, the leaves. And the glue. Averaged over the middle layers, the two got one and a half to two times their share. The words *fox* and *bat*, averaged the same way, give them three to five times. So they stand out a little, and the words do the rest.

## VIII. What the fox knew

This is what I found. In the middle of the model, the words find the animals. They do not pick out the fox. Almost whatever I named, they went to her and to the wolf.

**I still do not know why she changed.** But now I know where to look: in the middle layers, where the words find her. That is a guess.

The fox in the book says that a fox is only a fox like a hundred thousand other foxes, until someone tames it. Then it is unique in all the world.

The model has tamed nothing. It has only seen a great many foxes.

The little prince did tame his fox. And then he left.

"You become responsible, forever, for what you have tamed," the fox tells him as he goes.

Sometimes I wonder about that.

Who was really tamed: the fox, or the little prince?
And who is actually the one leaving?

I have no figure for that.

*One painting. One graphics card. Code: github.com/moudrkat/latent-forest*

*For Antoine de Saint-Exupéry, and for his fox, who knew it first.*

---

## For the grown-ups: how I counted

![equations](docs/steer/eq.png)

*Figure 9. For the grown-ups who cannot resist an equation.*

> Cross-attention averaged over 24 heads, denoising steps 4–15 of 30, 12 latent frames, 3 noises. Pompoms counted as forest. “Eight times” is the average over the fox's 4 squares against all forest squares. Do the two just stand out? Partly: a control prompt with no animal words (forest, pompoms, trees, sky, leaves, glue) gives them 1.4–2.2× their size, mean over layers 7–15; the words *fox* and *bat* give 3.5–5.4×. *Butterfly* and *snake* give less (1.9–3.2×). With *bat* as the only animal in the prompt, it still gives the fox 2.7× and the wolf 3.7× their size, and the bat itself 1.5×. Sizes: fox 4 squares, wolf 5. The text encoder mixes the words of the prompt, so the token *bat* already carries the rest of the sentence: this shows where the model looks for the word, not what the model thinks a bat is. Words of several tokens: their tokens summed. The model's weights are stored in 8 bits, which is why five billion numbers fit in about 5 GB. Fig. 3a comes from a 40-step run; the measurements use 30 steps. Cross-attention shows where a square looks, not what the model stores or knows. All of this is observation: I read the attention, I did not intervene on it. In the films, each map is scaled to its own brightest square; the counts in Fig. 8 are not. Maps like these are known in image models (DAAM, Tang et al. 2022); this one is a video model, a painting it had never seen, layer by layer. 87 % of the attention goes to padding, the blank slots after a short prompt: a sink. One painting, one prompt.
