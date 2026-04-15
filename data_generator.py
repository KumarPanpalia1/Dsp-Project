"""
Data Generator for Social Media Sentiment Analysis Dashboard.
Generates realistic synthetic social media posts across multiple platforms and topics.
"""

import random
import pandas as pd
from datetime import datetime, timedelta


# ─── Post Templates ────────────────────────────────────────────────────────────
# Organized by sentiment and topic for realistic generation

POSITIVE_TEMPLATES = {
    "Technology": [
        "Just upgraded to the new {product} and it's absolutely incredible! 🚀 The performance is insane #TechLover",
        "AI is literally changing everything. So excited about what's coming next! 🤖✨ #FutureTech",
        "This new update is *chef's kiss*. Finally, a company that listens to its users! 👏 #Innovation",
        "Been coding with {tool} all week and my productivity has skyrocketed 📈 Highly recommend!",
        "The future of tech looks so bright! Can't wait to see what {company} announces next 🔥",
        "Just built my first app using {tool} and I'm blown away by how easy it was! 💪 #DevLife",
        "Smart home setup is finally complete and it's like living in the future 🏠✨ #SmartHome",
        "This {product} is a game changer. Best investment I've made this year! 💯",
        "Machine learning is so fascinating. Just trained my first model and it actually works! 🎉 #ML",
        "Love how {company} keeps pushing boundaries. True innovation right there! 🌟",
        "The new {product} camera is unreal. Every photo looks professional 📸 #Photography",
        "Finally switched to {tool} for my workflow and never looking back. So much better! ⚡",
    ],
    "Politics": [
        "Really impressed by the new education reform bill. This could genuinely help millions of students 📚 #Education",
        "Great to see bipartisan cooperation on the infrastructure bill! This is how democracy should work 🤝",
        "The new climate policy is exactly what we needed. Bold leadership! 🌍 #ClimateAction",
        "Voter turnout numbers are incredible this year. Democracy is alive and well! 🗳️ #VoteMatters",
        "Love seeing young people getting more involved in local politics. The future is bright! ✨",
        "This policy reform is a step in the right direction. Progress takes time but we're getting there 💪",
        "Impressed by the transparency in the latest government report. More of this please! 📊",
        "Community organizing is making a real difference in our neighborhood. So proud! 🏘️",
    ],
    "Entertainment": [
        "Just watched {movie} and WOW. Best film I've seen in years! 🎬🍿 #MustWatch",
        "This new album by {artist} is absolute fire 🔥🎵 Can't stop listening on repeat!",
        "{show} season finale was PERFECT. They stuck the landing! 👏 #NoSpoilers",
        "The concert last night was magical. {artist} never disappoints live! 🎤✨ #BestNightEver",
        "This book has me completely hooked. Read 200 pages in one sitting! 📖❤️ #BookRecommendation",
        "The new {show} series is addictive. Binged the whole thing in one weekend 😅🎬",
        "Gaming community is so wholesome today. Love seeing people help each other out! 🎮💜",
        "Just discovered {artist} and my playlist will never be the same 🎧 Pure talent!",
        "The cinematography in {movie} is breathtaking. Every frame is a painting 🎨",
        "This game's storyline is incredible. Haven't been this emotional since {movie} 😭🎮",
    ],
    "Sports": [
        "WHAT A GAME! 🏆 Best match I've seen this season! The energy was unreal! #GameDay",
        "So proud of the team's comeback! Never give up mentality at its finest 💪🔥 #Champions",
        "{player} is on another level right now. Absolutely dominant performance! 🌟 #GOAT",
        "The atmosphere at the stadium was electric! Nothing beats live sports ⚡🏟️",
        "Amazing sportsmanship between the teams today. This is what sports is all about! 🤝",
        "Youth academy producing incredible talent. The future of the sport is in safe hands! 🌱⭐",
        "Personal best in my morning run today! 🏃‍♂️ Training is paying off #FitnessGoals",
        "What a season! Every single game was worth watching. Can't wait for next year! 🏆",
    ],
    "Health": [
        "6 months into my fitness journey and feeling better than ever! 💪 Consistency is key #HealthyLiving",
        "This new meditation app has been life-changing. My anxiety is so much more manageable now 🧘 #MentalHealth",
        "Just got my health checkup results - everything looks great! Prevention really works 🏥 ✅",
        "Plant-based diet for 3 months and my energy levels are through the roof! 🥗🌱 #Nutrition",
        "Finally sleeping 8 hours consistently and the difference is HUGE 😴✨ #SleepMatters",
        "The new research on gut health is fascinating. Taking care of my microbiome! 🔬",
        "Morning yoga has completely transformed my mornings. Highly recommend! 🧘‍♀️ #Wellness",
        "Just completed my first marathon! Can't believe I actually did it! 🏅🎉 #MarathonRunner",
    ],
}

NEGATIVE_TEMPLATES = {
    "Technology": [
        "This {product} update is terrible. Everything is slower and the UI is ugly now 😤 #Disappointed",
        "Can't believe {company} is charging THIS much for basically the same product. What a ripoff 💸",
        "My {product} crashed AGAIN. Third time this week. Absolutely unacceptable quality 😡 #TechFail",
        "Privacy concerns with {company} are getting worse. They clearly don't care about users 🔒❌",
        "Worst customer support experience ever. Been on hold for 2 hours with {company} 📞😤",
        "The new {tool} is so buggy it's unusable. How did this pass QA? #BrokenSoftware",
        "AI replacing jobs is NOT something to celebrate. Think about the real people affected 😔",
        "Planned obsolescence is killing the planet. My {product} stopped working after exactly 2 years 🗑️",
        "This data breach is horrifying. {company} needs to be held accountable! 🚨 #DataPrivacy",
        "So tired of subscription models for everything. Just let me buy the software once! 💰😤",
    ],
    "Politics": [
        "Another broken campaign promise. Politicians never change 😒 #PoliticsAsUsual",
        "This new policy is going to hurt small businesses badly. Did anyone even think this through? 😤",
        "The level of corruption being exposed is staggering. The system is fundamentally broken 💔",
        "Can't believe this bill passed. Completely ignores the needs of working families 😡 #Outraged",
        "Polarization is at an all-time high. We've lost the ability to have civil discourse 😔",
        "Tax money being wasted on this project while schools are underfunded. Priorities? 🏫💸",
        "Media bias is getting worse every day. Hard to find objective reporting anymore 📰😤",
        "Housing crisis is getting worse and nobody in power seems to care 🏠💔 #HousingCrisis",
    ],
    "Entertainment": [
        "Huge disappointment. {movie} was nothing like the trailer promised 😤🎬 #WasteOfMoney",
        "They really ruined {show} in the final season. What were the writers thinking? 💀",
        "This remake is an insult to the original. Please stop ruining classics 😡 #Hollywood",
        "Ticket prices for concerts are absolutely absurd now. $300 for nosebleed seats?! 🎫💸",
        "{artist}'s new album is so generic. Where's the creativity? 🎵😕 #Disappointed",
        "Another unnecessary sequel nobody asked for. Hollywood has run out of ideas 🙄",
        "The CGI in {movie} looks like it was made in 2005. Low effort trash 🗑️",
        "Streaming services raising prices AGAIN while adding more ads. Make it make sense 📺💰",
    ],
    "Sports": [
        "Worst refereeing I've ever seen! That was clearly a foul! 😤🟥 #Robbed",
        "Another loss. This team is going nowhere with this management 😡 #FireTheCoach",
        "Ticket prices are out of control. Average fans can't afford to go to games anymore 💸🏟️",
        "{player} completely choked under pressure. Millions in salary for THIS? 😤",
        "The doping scandal is a disgrace to the sport. Clean it up! 💉❌ #Cheating",
        "VAR is ruining football. Just let the game flow! ⚽😡 #VAROut",
        "So tired of the same teams winning everything. The league needs more parity 😒",
        "Injuries ruining what could have been an amazing season 😔💔 #Devastated",
    ],
    "Health": [
        "Healthcare costs are absolutely insane. $500 for a basic blood test? 🏥💸 #BrokenSystem",
        "Can't believe this diet fad is still being promoted. It's literally dangerous! ⚠️ #FakeFitness",
        "Mental health resources are so hard to access. The system is failing people who need help 😢",
        "Insurance denied my claim AGAIN. What am I even paying premiums for? 😡 #HealthcareFailure",
        "The misinformation about health on social media is frightening. Please listen to doctors 🩺",
        "Burnout is real and workplaces need to take it seriously. I'm exhausted 😴💔 #BurnoutCulture",
        "Prescription drug prices are criminal. People shouldn't have to choose between food and medicine 💊💸",
        "Waited 6 months for a specialist appointment. This is not acceptable healthcare 🏥⏰",
    ],
}

NEUTRAL_TEMPLATES = {
    "Technology": [
        "New {product} announced for release next month. Here are the specs 📱 #TechNews",
        "Interesting comparison between {product} and its competitors. Each has trade-offs 🤔",
        "{company} quarterly earnings report is out. Revenue up 3% year over year 📊",
        "The new software update includes 15 bug fixes and 3 new features. Downloading now 📥",
        "Tech conference schedule released. Lots of panels on AI and sustainability this year 📅",
        "Survey shows 65% of developers prefer {tool} for backend work. Thoughts? 💭",
        "New programming language benchmark results are in. Interesting data points 📈",
        "Cloud computing market expected to grow 20% by next year according to analysts 📊",
    ],
    "Politics": [
        "New bill introduced in Congress today regarding digital privacy regulations 📋",
        "Voter registration deadline is coming up. Make sure you're registered 🗳️ #CivicDuty",
        "City council meeting scheduled for Thursday to discuss the new zoning proposal 🏙️",
        "Election results: Turnout was 58% this cycle, up from 52% last time 📊",
        "New trade agreement signed between the two countries. Details still emerging 🌐",
        "Government report released on education spending. 450 pages of data analysis 📚",
        "Local election candidates announced. Three new faces running for council positions 🏛️",
        "Policy debate tonight at 8 PM. Both sides will present their positions on healthcare 📺",
    ],
    "Entertainment": [
        "New {movie} trailer just dropped. Opening weekend is set for March 15 🎬 #ComingSoon",
        "{show} renewed for another season. Production begins in spring 📺",
        "Box office numbers for the weekend: {movie} took the top spot with $45M 🎟️",
        "Music festival lineup announced. Over 50 artists across 3 stages 🎵📋",
        "Awards season nominees revealed. Some expected, some surprises in the list 🏆",
        "New streaming platform launching next quarter with 500+ titles at launch 📺",
        "Book adaptation in development. Casting decisions to be announced next month 📖",
        "Gaming expo dates confirmed for next summer. Early bird tickets available now 🎮",
    ],
    "Sports": [
        "Match scheduled for Saturday at 3 PM. Both teams are currently tied in standings ⚽📅",
        "Trade deadline approaching. Several teams looking at roster changes 🔄",
        "Practice session update: {player} returned to full training today 🏋️‍♂️",
        "League standings updated after this week's results. Full table in the link 📊",
        "Pre-season training camp begins next week. 30 players called up 🏟️",
        "Post-match stats: 55% possession, 12 shots, 4 on target. Full breakdown 📊⚽",
        "Draft picks announced for the upcoming season. Analysis thread below 🧵",
        "New stadium construction on schedule. Expected completion by next fall 🏗️",
    ],
    "Health": [
        "New study published on the effects of intermittent fasting. Mixed results reported 🔬",
        "WHO releases updated guidelines on daily water intake recommendations 💧",
        "Local hospital expanding emergency department. Construction begins next month 🏥",
        "Medical conference discusses latest findings on sleep and cognitive function 😴🧠",
        "Flu season statistics released. Numbers are consistent with previous years 📊",
        "New fitness tracker comparison review. Battery life varies significantly across models ⌚",
        "Nutrition facts label regulations being updated. New format rolls out next year 🏷️",
        "Health department reminder: Annual checkups recommended for adults over 30 🩺",
    ],
}

# ─── Filler Data ────────────────────────────────────────────────────────────────

PRODUCTS = ["iPhone 17", "Galaxy S26", "Pixel 10", "MacBook Pro M5", "Surface Pro 12", "iPad Air", "ThinkPad X2"]
COMPANIES = ["Apple", "Google", "Microsoft", "Samsung", "Tesla", "Meta", "Amazon", "OpenAI"]
TOOLS = ["VS Code", "Copilot", "ChatGPT", "Docker", "Kubernetes", "React", "Python", "Rust"]
MOVIES = ["Dune: Part Three", "Avatar 4", "The Batman 2", "Oppenheimer 2", "Interstellar Remastered"]
SHOWS = ["Stranger Things", "The Last of Us", "Wednesday", "House of the Dragon", "Squid Game"]
ARTISTS = ["Taylor Swift", "Bad Bunny", "Billie Eilish", "The Weeknd", "Kendrick Lamar", "Dua Lipa"]
PLAYERS = ["Mbappe", "Haaland", "LeBron", "Djokovic", "Shohei Ohtani", "Virat Kohli"]

PLATFORMS = ["Twitter", "Instagram", "Reddit", "Facebook"]

USERNAMES = {
    "Twitter": ["@techguru42", "@politijunkie", "@moviebuff", "@sportsfan99", "@healthnut", "@digitalNomad",
                "@codeWizard", "@newshound", "@fitlife", "@gamingPro", "@dataScience", "@cryptoKing",
                "@artsyVibes", "@musicLover", "@travelDiary", "@startup_life", "@eco_warrior"],
    "Instagram": ["tech.vibes", "politalk_daily", "cinephile.club", "sports.central", "wellness.journey",
                   "pixel.perfect", "code.aesthetic", "wanderlust.soul", "fit.motive", "gamer.zone",
                   "foodie.adventures", "art.therapy", "book.corner", "nature.lens"],
    "Reddit": ["u/TechEnthusiast", "u/PolicyWonk", "u/FilmCritic2024", "u/SportsAnalytics", "u/HealthScience",
               "u/ProgrammerHumor", "u/DataNerd", "u/GameTheory", "u/FitnessFreak", "u/BookWorm",
               "u/ScienceRocks", "u/AskReddit_fan", "u/WorldNews_reader"],
    "Facebook": ["Tech Today Group", "Citizens for Change", "Movie Lovers Community", "Fantasy League Hub",
                 "Healthy Living Tips", "Local News Network", "Parents Connect", "Foodies United",
                 "Gardening Club", "Book Club Weekly", "Alumni Network"],
}


def _fill_template(template: str) -> str:
    """Replace placeholders in a template with random realistic data."""
    replacements = {
        "{product}": random.choice(PRODUCTS),
        "{company}": random.choice(COMPANIES),
        "{tool}": random.choice(TOOLS),
        "{movie}": random.choice(MOVIES),
        "{show}": random.choice(SHOWS),
        "{artist}": random.choice(ARTISTS),
        "{player}": random.choice(PLAYERS),
    }
    result = template
    for placeholder, value in replacements.items():
        result = result.replace(placeholder, value)
    return result


def generate_data(n_posts: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic social media posts with realistic content.

    Args:
        n_posts: Number of posts to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: date, platform, username, topic, text, likes, shares, comments
    """
    random.seed(seed)

    # Sentiment distribution: 40% positive, 30% negative, 30% neutral
    sentiment_weights = ["Positive"] * 40 + ["Negative"] * 30 + ["Neutral"] * 30

    # Topic weights (some topics appear more frequently)
    topics = ["Technology", "Politics", "Entertainment", "Sports", "Health"]
    topic_weights = [25, 15, 25, 20, 15]  # percentage weights

    records = []
    base_date = datetime.now()

    for _ in range(n_posts):
        sentiment = random.choice(sentiment_weights)
        topic = random.choices(topics, weights=topic_weights, k=1)[0]
        platform = random.choice(PLATFORMS)
        username = random.choice(USERNAMES[platform])

        # Select template based on sentiment
        if sentiment == "Positive":
            template = random.choice(POSITIVE_TEMPLATES[topic])
        elif sentiment == "Negative":
            template = random.choice(NEGATIVE_TEMPLATES[topic])
        else:
            template = random.choice(NEUTRAL_TEMPLATES[topic])

        text = _fill_template(template)

        # Generate realistic engagement metrics based on platform and sentiment
        platform_multipliers = {"Twitter": 1.0, "Instagram": 1.5, "Reddit": 0.8, "Facebook": 1.2}
        sentiment_multipliers = {"Positive": 1.3, "Negative": 1.1, "Neutral": 0.7}

        base_likes = random.randint(5, 2000)
        multiplier = platform_multipliers[platform] * sentiment_multipliers[sentiment]

        likes = int(base_likes * multiplier)
        shares = int(likes * random.uniform(0.05, 0.35))
        comments = int(likes * random.uniform(0.03, 0.25))

        # Random date within last 30 days, with more posts on recent days
        days_ago = int(random.triangular(0, 30, 3))  # skew toward recent
        hours_ago = random.randint(0, 23)
        post_date = base_date - timedelta(days=days_ago, hours=hours_ago)

        records.append({
            "date": post_date.strftime("%Y-%m-%d %H:%M"),
            "platform": platform,
            "username": username,
            "topic": topic,
            "text": text,
            "likes": likes,
            "shares": shares,
            "comments": comments,
        })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = generate_data()
    print(f"Generated {len(df)} posts")
    print(f"Platforms: {df['platform'].value_counts().to_dict()}")
    print(f"Topics: {df['topic'].value_counts().to_dict()}")
    print(f"\nSample posts:")
    for _, row in df.head(5).iterrows():
        print(f"  [{row['platform']}] {row['text'][:80]}...")
