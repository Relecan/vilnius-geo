# 🎤 Presentation kit — "Kur čia?" (read me before you record)

This is everything you need to present the project clearly, in simple words, as if you
had never studied the subject. Your slides are in `docs/Kur_cia_slides.pdf` (5 slides).
Total talking time: **about 5 minutes**.

How to use this file:
1. Read **Part A** once — it builds your understanding so you can speak naturally.
2. Record using **Part B** — the word-for-word script, one block per slide.
3. Keep **Part C** (questions) and **Part D** (jargon translator) nearby.
4. Follow **Part E** (recording checklist) when you hit record.

Every number here is real and comes from the project's own results.

---

## PART A — Understand it first (so you don't sound like you're reading)

**The one-sentence idea.** We built a tool that looks at a photo of a Vilnius street and
guesses which part of the city — which *district* — the photo was taken in.

**Why that's useful.** People report problems to the city with photos — a broken bench, a
pothole, overflowing bins. Vilnius is divided into 21 district offices, and each one only
handles its own area. But photos usually lose their location: when you send a picture
through a messaging app, the invisible GPS tag gets stripped out. So a human has to figure
out where the photo was taken before it can go to the right office. Our tool does that
guess automatically from the picture alone — or at least narrows it down to three likely
districts.

**The five things you truly need to understand** (each with a plain analogy):

1. **What "the model" is.**
   It's not a database of streets. It's more like a person who has seen thousands of photos
   from each district and has learned the *general look and feel* of each one — the kind of
   buildings, how green it is, wide roads vs narrow old streets. When you show it a new
   photo, it says "this feels like Žvėrynas." It recognises a vibe, the way you can often
   tell a rich old neighbourhood from a motorway suburb at a glance.

2. **Where the photos and labels came from (no manual work).**
   We used **Mapillary**, a free public collection of street photos (like Google Street
   View, but open). Each photo still has its GPS location. We took the official Vilnius
   district map from **OpenStreetMap** and simply asked, for each photo, "which district
   does this GPS point fall inside?" — and that became its label. So the computer labelled
   all the photos by itself. We ended up with about **29,400 photos across 8 districts**.

3. **Why we trained a simple model first (the "baseline").**
   Before claiming our clever method is good, we need something dumb to compare against —
   a yardstick. Our yardstick is the simplest sensible method: shrink each photo to a tiny
   thumbnail and let a basic formula guess from the raw colours. If our clever model can't
   clearly beat that, it isn't worth the complexity. (Pure guessing would be right 1 in 8
   times — about 13% — because there are 8 districts.)

4. **How we made the test fair (this is the part graders love).**
   Imagine studying for an exam. If the teacher tests you on the exact questions you
   practised, your score is fake. Same risk here: if the computer learns a street and then
   we test it on *the same street* from a slightly different angle, it just memorised it,
   and our score would be dishonest. So we split the city into 500-metre squares and put
   **whole squares** either into "learning" or into "testing" — never both. The streets we
   test on are completely different streets from the ones it learned on. That makes the
   score honest.

5. **What the result means.**
   On streets it had never seen, the simple yardstick got the district right **34% of the
   time**. Our main model got it right **64% of the time** — and the correct district was in
   its **top three guesses 88% of the time**. So for a real city worker, almost nine out of
   ten times the right office is already on the shortlist. That's genuinely useful, and clearly
   better than the yardstick.

**The surprise finding (this makes you sound thoughtful).**
Before starting, we guessed that the Soviet-era apartment-block districts — the ones with
rows of identical concrete blocks — would be the hardest, because they look so samey. The
opposite happened. Those districts were the **easiest** for the computer (it got Pašilaičiai
right 74% of the time), precisely because their look is so consistent and recognisable. The
*hardest* were the historic central districts — the Old Town and the areas around it — which
all share mixed old architecture and leafy streets and sit next to each other, so they blur
together. We report what the data actually showed, not what we hoped.

---

## PART B — The word-for-word script (≈5 minutes)

Speak slowly and leave a tiny pause between sentences. The time targets are a guide.
`[ON SCREEN]` tells you what the audience sees; say the lines under **SAY**.

### ▶ Slide 1 — The project  (~30 seconds)
`[ON SCREEN]` Title "Kur čia?", your name, and one example photo with the answer
"Žvėrynas — 90%".

**SAY:**
> "Hello. Our project is called *Kur čia?* — Lithuanian for *'where is this?'*.
> The idea is simple: you show it a photo of a Vilnius street, and it tells you which
> part of the city the photo was taken in.
> Here's one real example. We gave it this street photo, and it correctly answered
> 'Žvėrynas' — and it was 90% sure. That's the whole project in one picture: a photo
> goes in, a neighbourhood comes out."

### ▶ Slide 2 — The problem  (~60 seconds)
`[ON SCREEN]` "The Problem", four bullet points, and the map of Vilnius districts.

**SAY:**
> "So why would anyone want this? Vilnius is split into 21 district offices, and each one
> only deals with its own area. People report local problems — a broken bench, a pothole,
> rubbish — by sending a photo to the city. The trouble is that photos usually lose their
> location: when you send a picture through a messaging app, the hidden GPS tag gets
> stripped out. So a person has to work out where each photo was taken before it can be
> sent to the right office. Our tool does that automatically — or at least narrows it to
> three likely districts.
> For the data, we used a free public collection of street photos called Mapillary — think
> of an open version of Street View. Every photo still knows its own GPS location, so we
> used the official district map to label each photo automatically. No labelling by hand.
> That gave us about 29,400 photos across 8 districts."

### ▶ Slide 3 — The models  (~70 seconds)
`[ON SCREEN]` Three cards — "Baseline", "Our model" (CNN) and "Transformer" — and three steps: Split, Settings, Test.

**SAY:**
> "To be honest about whether our method is any good, we built two things.
> First, a deliberately simple method as a yardstick — we shrink each photo to a tiny
> thumbnail and let a basic formula guess from the colours. If we can't beat that, our
> clever method isn't worth it.
> Second, two real models, as our lecturer suggested. The first is a CNN — a program that
> learns visual patterns, the shapes of buildings, roofs, windows, how green a street is,
> from thousands of examples. The second, more advanced one is a transformer: it cuts the
> photo into small patches and lets every patch "look at" every other patch, so it can
> combine clues from different parts of the photo. Both got a head start from models already
> trained on general photos, and then we taught them Vilnius. The transformer, which our app
> uses, has about 27 million internal settings it tuned by itself.
> We also collected far more photos — over 29,000 instead of the first 7,000 — because these
> models learn better from more examples, and we let the model see the whole wide street
> photo instead of just a square from the middle.
> The most important part is how we tested it fairly. We divided the city into 500-metre
> squares and used whole squares either for learning or for testing — never both. So it's
> always tested on completely different streets from the ones it learned on. That's like
> making sure a student never sees the exam questions in advance. We tested on about
> 2,400 photos it had never seen."

### ▶ Slide 4 — Results and five failures  (~70 seconds)
`[ON SCREEN]` Two big numbers (34% and 64%), the "worth it?" line, and the table of 5 failures.

**SAY:**
> "Here are the results, measured on those unseen streets.
> The simple yardstick got the district right 34% of the time. Our transformer got it right
> 64% of the time — and the correct district was in its top three guesses 88% of the time.
> The CNN was neck and neck at 65%; we use the transformer because it did better on the
> photos we used for choosing, and its top three is more reliable. Our very first version
> only got 45%, so more photos and better models added almost 20 points. For comparison,
> blind guessing would be right about 13%. So the model is clearly worth it: almost nine
> times out of ten the right office is already on the shortlist.
> We also looked honestly at where it fails. Here are five real mistakes: apartment blocks
> that look exactly like another district's; old 19th-century facades that look just like
> the Old Town next door; a washed-out winter photo; and two dark night photos from a car's
> dashboard camera. What they all share is simple — in each one, there's nothing in the
> picture that actually tells the two districts apart, so even a person would struggle.
> And one surprise: we expected the Soviet-era apartment blocks to be hardest because they
> look so similar. In fact they were the *easiest* — their look is so consistent that it's
> recognisable. The hardest were the historic central districts, which all blend together."

### ▶ Slide 5 — Live demonstration  (~30 seconds)
`[ON SCREEN]` The app link, the QR code, and the GitHub link.

**SAY:**
> "Finally, it's a real working app, online, that anyone can try. You scan this QR code or
> open the link, upload a street photo or take one, and it gives you its three best guesses
> with a map. Everything — the code and the model — is public on GitHub.
> [If live in the room:] Let's try it right now on a photo taken out of the window — we're
> in the Naujamiestis district. Thank you."

*(For the recording, if you can't do it live, say: "Let me show it in action," and screen-record
yourself uploading one of the sample photos and getting an answer.)*

---

## PART C — Likely questions, with simple answers

Keep answers to 1–2 sentences. These are the ones most likely to come up.

- **"How does it actually work — does it store every street?"**
  No. It doesn't memorise streets. It learned the general *look* of each district from
  thousands of examples, and matches a new photo to the closest look.

- **"Why is 64% good? That's not that high."**
  Because the honest baseline is 34% and blind guessing is 13%, and because the right answer
  is in the top three 88% of the time — which is what matters for routing to an office.

- **"What's the difference between the CNN and the transformer?"**
  The CNN looks at small neighbourhoods of the photo and builds up; the transformer lets
  every part of the photo look at every other part, so it can combine distant clues. On our
  test photos they tied (CNN 65%, transformer 64%); the transformer's top three is better
  (88% vs 84%), so the app uses it.

- **"Did more photos really help?"**
  Yes. The same CNN trained on 900 photos per district scored 45%; trained on up to 3,000
  per district it scored 57%, measured on exactly the same test photos. Using every photo
  we had for learning, plus the whole wide photo, pushed it to 64-65%.

- **"Isn't it just memorising?"**
  Partly — on photos it learned from it's right about 98% of the time, on new streets 64%.
  That's why we only report the score on streets it never saw, and fought memorising with
  more photos and training tricks. The 64% is the honest number.

- **"Why compare to a simple model at all?"**
  To prove the complex model earns its keep. If the simple one did just as well, the extra
  complexity wouldn't be justified.

- **"How did you avoid cheating / overfitting?"**
  We tested on completely different streets from the ones it learned on, by splitting the
  city into map squares. The model never saw the test streets during learning.

- **"Isn't using a pre-trained model cheating?"**
  No — it's standard practice, and it was allowed. We started from a model that understands
  general photos, then taught it Vilnius specifically. It still had to learn our city from
  our labelled photos.

- **"What if the photo is from Kaunas or a forest?"**
  It will still pick one of the 8 Vilnius districts — that's a known limitation. A real
  system would add an "elsewhere / not sure" option.

- **"Why only 8 districts?"**
  Those had the most available photos, and they include the interesting mix of Soviet blocks
  and historic centre that made the findings worth telling.

- **"What would you improve with more time?"**
  More districts, an "elsewhere" option, and more winter and night photos, since those are
  where it struggles most.

- **"How would the city actually use it?"**
  Automatically send a photo without GPS to the most likely office, or shortlist three, with
  a person confirming.

- **"What about people's privacy?"**
  Mapillary automatically blurs faces and licence plates, and we used only its public photos.

---

## PART D — Jargon translator (say the right-hand version)

| Don't say | Say instead |
|---|---|
| neural network / CNN / ResNet-18 | "a program that's good at recognising patterns in images" |
| transformer / Swin-T / attention | "a newer kind of image program where every part of the photo looks at every other part" |
| model | "the tool" or "the program" |
| training the model | "teaching it from examples" |
| dataset | "our collection of photos" |
| parameters (28 million) | "internal settings it tuned by itself" |
| pretrained / fine-tuned | "we gave it a head start, then taught it Vilnius" |
| baseline | "a simple method we use as a yardstick" |
| accuracy / top-1 | "how often it gets the exact district right" |
| top-3 accuracy | "how often the right district is in its three best guesses" |
| test set / held-out data | "streets it had never seen before" |
| overfitting / leakage | "accidentally testing it on streets it already learned — which we avoided" |
| confusion matrix | "a table of what it mixes up with what" |
| Grad-CAM | "a way to see which part of the photo it paid attention to" |
| epochs / learning rate / AdamW | *(don't mention these at all)* |

---

## PART E — Recording checklist

- [ ] **Open the app and wake it up 5 minutes before** recording. Free apps go to sleep;
      the first visit takes ~30 seconds to load. Link:
      `https://vilnius-geo-wwec3bxy4xbformhcvrspa.streamlit.app`
- [ ] Have **one sample photo ready** to upload for the demo (there's a "🎲 Random test
      photo" button in the app if you want an easy one).
- [ ] Record the **slides full-screen**; show your slides, not this script. Put this script
      on your phone or a second screen.
- [ ] Speak **slowly**, pause between sentences. It always feels too slow to you and sounds
      right to the listener.
- [ ] If you stumble, **stop and restart the sentence** — you can edit, or just keep the
      better take.
- [ ] Keep each slide to its time target; the whole talk is about **5 minutes**.
- [ ] For the demo moment, either do it live or **screen-record uploading one photo** and
      show the three guesses and the map.
- [ ] End on the app slide with a clear "thank you."

**The two numbers to never forget:** simple yardstick **34%**, our model **64%** — and the
right answer is in the top three **88%** of the time.
