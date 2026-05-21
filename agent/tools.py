from typing import Dict, Optional


# ---- 工具函数实现 ----

def weather_api(city: str) -> Dict:
    weather_db = {
        "Tokyo": "Sunny 22C",
        "Beijing": "Cloudy 18C",
        "Singapore": "Rainy 30C",
        "Shanghai": "Overcast 20C",
        "New York": "Windy 15C",
        "London": "Foggy 12C",
        "Bangkok": "Hot 35C",
        "Seoul": "Clear 10C"
    }
    return {
        "city": city,
        "weather": weather_db.get(city, "Unknown")
    }


def hotel_api(city: str, budget: int) -> Dict:
    hotel_db = {
        "Tokyo": "Tokyo Grand Hotel",
        "Beijing": "Beijing Comfort Inn",
        "Singapore": "Marina Bay Lodge",
        "Shanghai": "Shanghai Bund Hotel",
        "New York": "Manhattan Suites",
        "London": "Thames View Hotel",
        "Bangkok": "Siam Riverside",
        "Seoul": "Gangnam Central"
    }
    return {
        "city": city,
        "hotel": hotel_db.get(city, f"{city} Budget Hotel"),
        "price": min(budget * 0.8, budget)
    }


def flight_api(origin: str, destination: str, date: str) -> Dict:
    return {
        "origin": origin,
        "destination": destination,
        "date": date,
        "flight": f"CA{hash(origin + destination) % 9000 + 1000}",
        "price": 800 + len(origin + destination) * 50
    }


def attraction_api(city: str, category: Optional[str] = None) -> Dict:
    attraction_db = {
        "Tokyo": ["Senso-ji Temple", "Shibuya Crossing", "Meiji Shrine"],
        "Beijing": ["Great Wall", "Forbidden City", "Temple of Heaven"],
        "Singapore": ["Marina Bay Sands", "Gardens by the Bay", "Sentosa"],
        "Shanghai": ["The Bund", "Yu Garden", "Oriental Pearl Tower"],
        "New York": ["Statue of Liberty", "Central Park", "Times Square"],
        "London": ["Big Ben", "British Museum", "Tower of London"],
        "Bangkok": ["Grand Palace", "Wat Arun", "Khao San Road"],
        "Seoul": ["Gyeongbokgung", "Myeongdong", "N Seoul Tower"]
    }
    attractions = attraction_db.get(city, [])
    if category == "nature":
        attractions = [a for a in attractions if any(k in a for k in ["Garden", "Park", "Bay"])]
    elif category == "culture":
        attractions = [a for a in attractions if any(k in a for k in ["Temple", "Palace", "Museum", "Shrine", "Forbidden", "Gyeongbokgung"])]
    return {
        "city": city,
        "category": category,
        "attractions": attractions
    }


def restaurant_api(city: str, cuisine: Optional[str] = None) -> Dict:
    restaurant_db = {
        "Tokyo": ["Sushi Dai", "Ramen Street", "Izakaya Lane"],
        "Beijing": ["Quanjude Roast Duck", "Din Tai Fung", "Haidilao"],
        "Singapore": ["Hawker Chan", "Jumbo Seafood", "Song Fa Bak Kut Teh"],
        "Shanghai": ["Jesse Restaurant", "Fu 1039", "Xiaolongbao King"],
        "New York": ["Peter Luger Steak", "Joe's Pizza", "Katz's Deli"],
        "London": ["Dishoom", "The Wolseley", "Sketch"],
        "Bangkok": ["Jay Fai", "Supanniga", "Bo.Lan"],
        "Seoul": ["Jungsik", "Gwangjang Market", "Bukchon Kalguksu"]
    }
    restaurants = restaurant_db.get(city, [])
    return {
        "city": city,
        "cuisine": cuisine,
        "restaurants": restaurants
    }


def currency_api(from_currency: str, to_currency: str, amount: float) -> Dict:
    rates = {"USD": 1.0, "CNY": 7.2, "JPY": 150.0, "KRW": 1350.0, "GBP": 0.8, "THB": 35.0, "SGD": 1.35, "EUR": 0.92}
    from_rate = rates.get(from_currency, 1.0)
    to_rate = rates.get(to_currency, 1.0)
    converted = amount / from_rate * to_rate
    return {
        "from_currency": from_currency,
        "to_currency": to_currency,
        "amount": amount,
        "converted": round(converted, 2),
        "rate": round(to_rate / from_rate, 4)
    }


def translation_api(text: str, target_language: str) -> Dict:
    return {
        "original": text,
        "target_language": target_language,
        "translated": f"[{target_language}] {text}"
    }


def taxi_api(origin: str, destination: str) -> Dict:
    return {
        "origin": origin,
        "destination": destination,
        "estimated_fare": 20 + len(origin + destination) * 3,
        "estimated_minutes": 15 + len(origin + destination) * 2
    }


def visa_api(country: str, passport: str) -> Dict:
    visa_free = {
        ("Japan", "China"): "Visa required",
        ("China", "Japan"): "Visa required",
        ("Singapore", "China"): "Visa-free 15 days",
        ("China", "Singapore"): "Visa-free 30 days",
        ("USA", "UK"): "Visa-free 90 days (ESTA)",
        ("Thailand", "China"): "Visa-free 30 days",
        ("China", "Thailand"): "Visa-free 30 days",
        ("South Korea", "China"): "Visa required",
        ("China", "South Korea"): "Visa required"
    }
    requirement = visa_free.get((country, passport), "Check with embassy")
    return {
        "destination_country": country,
        "passport_country": passport,
        "requirement": requirement
    }


def map_api(location: str, transport: str = "driving") -> Dict:
    return {
        "location": location,
        "transport": transport,
        "estimated_time": f"{15 + hash(location) % 45} minutes"
    }


# ---- 工具函数注册表 ----
TOOLS = {
    "weather_api": weather_api,
    "hotel_api": hotel_api,
    "flight_api": flight_api,
    "attraction_api": attraction_api,
    "restaurant_api": restaurant_api,
    "currency_api": currency_api,
    "translation_api": translation_api,
    "taxi_api": taxi_api,
    "visa_api": visa_api,
    "map_api": map_api
}

# ---- 原生 Function Calling 的 tool schema（对齐 BFCL / OpenAI 规范）----
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "weather_api",
            "description": "Get current weather information for a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name to query weather for"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "hotel_api",
            "description": "Find a hotel in a given city within the specified budget",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name to search for hotels"},
                    "budget": {"type": "integer", "description": "The maximum budget per night in CNY"}
                },
                "required": ["city", "budget"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "flight_api",
            "description": "Search for flights between two cities on a specific date",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "The departure city"},
                    "destination": {"type": "string", "description": "The arrival city"},
                    "date": {"type": "string", "description": "The travel date in YYYY-MM-DD format"}
                },
                "required": ["origin", "destination", "date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "attraction_api",
            "description": "Search for tourist attractions in a city, optionally filtered by category",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name to search attractions"},
                    "category": {"type": "string", "description": "Optional category filter: nature or culture", "enum": ["nature", "culture"]}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "restaurant_api",
            "description": "Search for restaurants in a city, optionally filtered by cuisine type",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name to search restaurants"},
                    "cuisine": {"type": "string", "description": "Optional cuisine type filter (e.g. Chinese, Japanese, Italian)"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "currency_api",
            "description": "Convert an amount from one currency to another",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {"type": "string", "description": "The source currency code (e.g. USD, CNY, JPY)"},
                    "to_currency": {"type": "string", "description": "The target currency code (e.g. USD, CNY, JPY)"},
                    "amount": {"type": "number", "description": "The amount to convert"}
                },
                "required": ["from_currency", "to_currency", "amount"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "translation_api",
            "description": "Translate text into a target language",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to translate"},
                    "target_language": {"type": "string", "description": "The target language (e.g. English, Chinese, Japanese)"}
                },
                "required": ["text", "target_language"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "taxi_api",
            "description": "Estimate taxi fare and travel time between two locations",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "The pickup location"},
                    "destination": {"type": "string", "description": "The drop-off location"}
                },
                "required": ["origin", "destination"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "visa_api",
            "description": "Check visa requirements for traveling to a country with a specific passport",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string", "description": "The destination country"},
                    "passport": {"type": "string", "description": "The passport country of the traveler"}
                },
                "required": ["country", "passport"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "map_api",
            "description": "Get directions and estimated travel time to a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The destination location"},
                    "transport": {"type": "string", "description": "Transport mode: driving, walking, or transit", "enum": ["driving", "walking", "transit"], "default": "driving"}
                },
                "required": ["location"]
            }
        }
    }
]
