"""The aspect taxonomy: the section headings of every place dossier.

`question` is what the decision model is asked. `pattern` is a keyword regex used for the
level-A (model-free) ledger built at ingest; the compile step replaces it with model judgments.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Aspect:
    id: str
    label: str
    question: str
    pattern: str


ASPECTS: list[Aspect] = [
    Aspect("live_music", "Live music", "live music or performers (jazz, bands, piano, singers)",
           r"jazz|live music|\bband\b|\btrio\b|quartet|saxophon|trumpet|\bbrass\b|pianist|piano|singer|musician|\bblues\b|on stage|live entertainment"),
    Aspect("cocktails", "Cocktails", "cocktails and mixed drinks, and how good they are",
           r"cocktail|martini|sazerac|old fashioned|negroni|mixolog|daiquiri|hurricane|manhattan|mojito|margarita|bartender"),
    Aspect("beer_wine", "Beer and wine", "beer, wine or the drinks list beyond cocktails",
           r"\bbeer|\bdraft\b|\bipa\b|brewery|\bwine|sommelier|\bpint|on tap"),
    Aspect("food", "Food", "food quality and standout dishes",
           r"delicious|tasty|flavor|\bdish|entree|appetizer|gumbo|po.?boy|oyster|seafood|\bchef\b|cooked|crawfish|jambalaya"),
    Aspect("romance", "Date night", "suitability for a date or romantic occasion",
           r"romantic|date night|date spot|\bdate\b|anniversary|intimate|candle|special occasion|honeymoon"),
    Aspect("atmosphere", "Atmosphere", "atmosphere, decor and overall vibe",
           r"atmosphere|ambiance|ambience|\bvibe|decor|courtyard|\bdim\b|lighting|charming|cozy|classy|elegant|trendy|dive bar|speakeasy"),
    Aspect("noise", "Noise and crowd", "noise level, crowding and whether conversation is easy",
           r"\bloud|noisy|\bquiet|conversation|hear each other|crowded|packed|shout"),
    Aspect("service", "Service", "service and staff",
           r"service|server|waiter|waitress|\bstaff|friendly|\brude|attentive|hostess"),
    Aspect("value", "Price and value", "prices and value for money",
           r"\bprice|expensive|cheap|pricey|worth|\bvalue|overpriced|affordable|\bdeal|happy hour"),
    Aspect("wait", "Wait and reservations", "waits, lines and reservations",
           r"\bwait(?:ed|ing|s)?\b|\bline\b|reservation|reserve|queue|seated"),
    Aspect("outdoor", "Outdoor and views", "outdoor seating, patios, courtyards, balconies or views",
           r"patio|courtyard|outdoor|balcony|rooftop|\bgarden\b|\bview|terrace"),
    Aspect("groups", "Groups", "suitability for groups, parties and celebrations",
           r"\bgroup|party|birthday|bachelor|celebrat"),
    Aspect("family", "Families", "suitability for children and families",
           r"\bkid|child|family|stroller|high chair"),
    Aspect("late_night", "Late night", "late-night hours and after-midnight scene",
           r"late night|late-night|after midnight|\b2 ?am\b|open late|24 hours|after hours"),
    Aspect("brunch", "Brunch", "brunch and breakfast",
           r"brunch|breakfast|mimosa|bloody mary|benedict|bottomless"),
    Aspect("dietary", "Dietary needs", "vegetarian, vegan, gluten-free or allergy options",
           r"vegetarian|vegan|gluten|dairy.?free|allerg|halal|kosher"),
    Aspect("local", "Local feel", "whether it feels local and authentic or touristy",
           r"\blocals?\b|tourist|authentic|hidden gem|off the beaten"),
    Aspect("coffee_dessert", "Coffee and dessert", "coffee, desserts and sweets",
           r"coffee|espresso|latte|dessert|beignet|\bcake|ice cream|praline"),
]

BY_ID = {a.id: a for a in ASPECTS}
