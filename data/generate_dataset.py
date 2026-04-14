"""
Synthetic Fake Review Dataset Generator
Generates labeled genuine and fake reviews for training.
"""

import csv
import os
import random

# --- Review templates ---

GENUINE_TEMPLATES = [
    "I bought this {product} about {time} ago and so far it's been {quality}. The {feature} works as expected, though I wish the {weakness} were better. Overall, {rating}/5.",
    "After using this {product} for {time}, I can say it's {quality}. The build quality is {build} and {feature} is a nice touch. {complaint} But for the price, it's a fair deal.",
    "Honestly, this {product} is just okay. The {feature} is decent but nothing special. I've had it for {time} and it does the job. Wouldn't say it's the best but not the worst either.",
    "I needed a {product} for {use_case} and this one fit the bill. It's been {time} since I got it. The {feature} is great but {weakness} could use improvement. {rating}/5 for me.",
    "Got this {product} as a gift. It's been {time} since I started using it. The {quality} quality surprised me. {feature} is the standout, though {weakness} is a minor annoyance.",
    "This {product} has been reliable for the {time} I've owned it. The {feature} works well for {use_case}. Not perfect — {weakness} bothers me a little — but overall it's {quality}.",
    "I did a lot of research before buying this {product}. For {use_case}, it's been {quality} over the past {time}. The {feature} is helpful, and {weakness} is the only real downside.",
    "Returning this {product} after {time}. The {feature} was fine but the {weakness} was a dealbreaker. Really disappointed because the reviews were so positive. {rating}/5.",
    "Mixed feelings about this {product}. On one hand, the {feature} is excellent. On the other, the {weakness} is frustrating. It's been {time} and I'm still undecided. Around {rating}/5.",
    "Expected more from this {product}. The {weakness} is quite noticeable and the {feature} doesn't fully make up for it. Had it for {time}. Just average honestly. {rating}/5.",
    "This {product} exceeded expectations for {use_case}. After {time}, the {feature} still works well. The {weakness} is minor. I'd recommend it if you need something reliable.",
    "Decent {product} for the price. The {feature} works but isn't anything groundbreaking. After {time} of use, I'm fairly satisfied. {weakness} is the only thing I'd change.",
    "My old {product} broke so I replaced it with this one. Been {time} now. The {feature} is comparable to pricier options. {weakness} is noticeable but livable. {rating}/5.",
    "I'm a picky buyer and this {product} met most of my needs. The {feature} is well-implemented. After {time}, only the {weakness} stands out as an issue. Solid {rating}/5.",
    "Not bad for a budget {product}. I use it daily for {use_case} and after {time} it still holds up. The {feature} is surprisingly good. {weakness} is the main trade-off.",
]

FAKE_TEMPLATES = [
    "AMAZING {product}!!! BEST EVER!!! I love it so much, everyone should buy this RIGHT NOW!!! 5/5 stars absolutely PERFECT in every way!!!",
    "This is the greatest {product} I have ever purchased in my entire life. It changed everything. I cannot imagine living without it. Buy it now. You won't regret it ever.",
    "WOW just WOW!!! This {product} is INCREDIBLE. I bought {count} for my whole family and everyone LOVES it. Best purchase EVER made. Nothing compares to this!!!",
    "I was skeptical but this {product} BLEW MY MIND!!! Absolutely flawless in every single way. If I could give it 10 stars I would. BUY IT NOW!!!",
    "This {product} is a LIFE CHANGER!!! I can't believe how AMAZING it is. Everyone I know is buying one now. Don't waste time with other products, this is THE ONE!!!",
    "5 stars is not enough for this {product}!!! It is PERFECTION. I have never been so happy with a purchase. My life is completely different now. HIGHLY RECOMMENDED!!!",
    "DO NOT HESITATE to buy this {product}!!! It is PERFECT beyond words. I have bought many products but NOTHING comes close to this. Absolutely STUNNING quality!!!",
    "My friend recommended this {product} and it EXCEEDS ALL EXPECTATIONS!!! Best quality, best design, best everything!!! I gave one to every person I know!!!",
    "TERRIBLE product!!! DO NOT BUY!!! This {product} is the worst thing I've ever bought. Complete waste of money. ZERO stars if I could. Absolutely HORRIBLE!!!",
    "SCAM ALERT!!! This {product} is FAKE and CHEAP. Broke on the first day. The company is a FRAUD. DON'T TRUST THE POSITIVE REVIEWS!!! Save your money!!!",
    "WORST {product} EVER!!! DO NOT TRUST THE SELLER!!! I'm filing a complaint. Everyone needs to know this is GARBAGE. Pure trash quality. AVOID AVOID AVOID!!!",
    "Completely USELESS {product}. I want my money back RIGHT NOW. The quality is DISGUSTING. I have never been so ANGRY about a purchase. ZERO STARS!!!",
    "This {product} gave me the best experience I have ever had. From the moment I opened the box I knew it was special. Truly a masterpiece of modern engineering. Recommend to everyone.",
    "I have searched for years for the perfect {product} and I finally found it. There are no flaws. No weaknesses. It does everything perfectly. I am a customer for life.",
    "After buying this {product} my productivity went up 300%. My boss noticed, my friends noticed, even my dog noticed! This is absolutely the best investment I have ever made!!!",
    "Save yourself time and just buy this {product}. Don't look at any others. This is the only one you need. I promise you will not be disappointed. Trust me, I'm an expert.",
    "I created this account just to say how AMAZING this {product} is. Everyone reading this needs to buy one immediately. It will change your life guaranteed!!!",
    "Never writing reviews but had to for this {product}. It is literally FLAWLESS. No issues at all. Works perfectly every time without exception. Greatest purchase of the decade.",
]

PRODUCTS = [
    "laptop", "headphones", "phone case", "backpack", "water bottle",
    "keyboard", "mouse", "monitor", "camera", "speaker", "tablet",
    "charger", "desk lamp", "chair", "blender", "air purifier",
    "smartwatch", "earbuds", "router", "power bank", "coffee maker",
]

TIMES = [
    "a week", "two weeks", "a month", "two months", "three months",
    "six months", "a year", "a few days", "roughly a month",
]

QUALITIES = [
    "pretty good", "decent", "solid", "impressive", "satisfactory",
    "above average", "okay", "fine", "alright", "surprisingly good",
]

FEATURES = [
    "battery life", "display", "build quality", "sound quality",
    "portability", "design", "connectivity", "performance",
    "ease of use", "durability", "weight", "size",
]

WEAKNESSES = [
    "battery life", "customer support", "packaging", "instructions",
    "weight", "noise level", "price", "color options", "setup process",
    "cable quality", "software", "app integration",
]

BUILDS = ["solid", "decent", "premium-feeling", "okay", "average", "surprisingly good"]

USE_CASES = [
    "work", "school", "travel", "home office", "gaming",
    "daily commute", "workouts", "cooking", "streaming", "studying",
]

COMPLAINTS = [
    "The packaging was a bit damaged on arrival.",
    "Customer support took a while to respond.",
    "The manual could be clearer.",
    "Shipping was slower than expected.",
    "Setup took longer than I thought.",
    "",
    "",
    "",
]

RATINGS = ["3", "3.5", "4", "4.5", "2.5", "3", "4"]
COUNTS = ["2", "3", "5", "4", "6", "10"]


def fill_template(template, is_fake=False):
    """Fill a template with random values."""
    return template.format(
        product=random.choice(PRODUCTS),
        time=random.choice(TIMES),
        quality=random.choice(QUALITIES),
        feature=random.choice(FEATURES),
        weakness=random.choice(WEAKNESSES),
        build=random.choice(BUILDS),
        use_case=random.choice(USE_CASES),
        complaint=random.choice(COMPLAINTS),
        rating=random.choice(RATINGS),
        count=random.choice(COUNTS),
    )


def generate_dataset(num_samples=1000, output_path=None):
    """Generate a labeled dataset of genuine and fake reviews."""
    if output_path is None:
        output_path = os.path.join(os.path.dirname(__file__), "reviews.csv")

    reviews = []

    half = num_samples // 2

    # Generate genuine reviews
    for _ in range(half):
        template = random.choice(GENUINE_TEMPLATES)
        review = fill_template(template, is_fake=False)
        reviews.append({"review": review, "label": "genuine"})

    # Generate fake reviews
    for _ in range(num_samples - half):
        template = random.choice(FAKE_TEMPLATES)
        review = fill_template(template, is_fake=True)
        reviews.append({"review": review, "label": "fake"})

    # Shuffle
    random.shuffle(reviews)

    # Write CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "label"])
        writer.writeheader()
        writer.writerows(reviews)

    print(f"[✓] Dataset generated: {output_path}")
    print(f"    Total reviews : {len(reviews)}")
    print(f"    Genuine       : {half}")
    print(f"    Fake          : {num_samples - half}")

    return output_path


if __name__ == "__main__":
    generate_dataset(num_samples=1200)
