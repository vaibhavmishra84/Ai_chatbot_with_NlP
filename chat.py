from flask import Flask, render_template, request, jsonify
import random
import string
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download NLTK data (only first time)
nltk.download('punkt')
nltk.download('wordnet')

app = Flask(__name__)

lemmatizer = WordNetLemmatizer()

# Knowledge base
knowledge_base = [
    {"patterns": ["hello", "hi", "hey"], "responses": ["Hello!", "Hi there!", "Hey! How can I assist you today?"]},
    {"patterns": ["how are you", "how do you do"], "responses": ["I'm an AI, but I'm doing great!", "I'm always ready to help you!"]},
    {"patterns": ["your name", "who are you"], "responses": ["I am CodTech Advanced Chatbot 🤖", "You can call me CodTech Assistant!"]},
    {"patterns": ["bye", "goodbye", "see you"], "responses": ["Goodbye! Have a wonderful day!", "See you soon!", "Bye! Take care."]},
    {"patterns": ["help", "what can you do"], "responses": [
        "I can answer greetings, tell you my name, help with basic questions, and chat casually.",
        "Try asking about my name, or say hello!"
    ]},
      {"patterns": ["thanks", "thank you"], "responses": ["You're welcome!", "Glad I could help!", "Anytime!"]},
    {"patterns": ["what is the time", "current time", "tell me the time"], "responses": ["Sorry, I can't check the time, but your device can!"]},
    {"patterns": ["what is the date", "today's date", "current date"], "responses": ["Sorry, I can't check the date, but your device can!"]},
    {"patterns": ["weather"], "responses": ["I can't check the weather yet, but I hope it's nice where you are!"]},
    {"patterns": ["joke"], "responses": ["Why did the computer show up at work late? It had a hard drive!"]},
    {"patterns": ["open google"], "responses": ["Please open Google in your browser."]},
    {"patterns": ["open youtube"], "responses": ["Please open YouTube in your browser."]},
    {"patterns": ["play music"], "responses": ["I can't play music, but you can use your favorite app!"]},
    {"patterns": ["set alarm"], "responses": ["I can't set alarms, but your phone can!"]},
    {"patterns": ["call mom"], "responses": ["I can't make calls, but you can use your phone!"]},
    {"patterns": ["send message"], "responses": ["I can't send messages, but you can use your messaging app!"]},
    {"patterns": ["reminder"], "responses": ["I can't set reminders, but your device can!"]},
    {"patterns": ["calculator"], "responses": ["Type 'add 5 7' to calculate the sum of two numbers."]},
    {"patterns": ["add", "sum", "calculate"], "responses": ["Please enter two numbers separated by space to add."]},
    {"patterns": ["news"], "responses": ["Check your favorite news app or website for updates."]},
    {"patterns": ["sports"], "responses": ["Which sport do you want to know about?"]},
    {"patterns": ["cricket score"], "responses": ["Check the latest cricket scores online!"]},
    {"patterns": ["football score"], "responses": ["Check the latest football scores online!"]},
    {"patterns": ["movie"], "responses": ["Which movie are you interested in?"]},
    {"patterns": ["movie time"], "responses": ["Check your local cinema listings for movie times."]},
    {"patterns": ["nearest restaurant"], "responses": ["Use Google Maps to find nearby restaurants."]},
    {"patterns": ["order food"], "responses": ["Try using a food delivery app!"]},
    {"patterns": ["book cab"], "responses": ["Use Ola, Uber, or your favorite cab app!"]},
    {"patterns": ["traffic"], "responses": ["Check Google Maps for traffic updates."]},
    {"patterns": ["translate"], "responses": ["Which language do you want to translate to?"]},
    {"patterns": ["currency rate"], "responses": ["Check online for the latest currency rates."]},
    {"patterns": ["stock price"], "responses": ["Check your stock app or website for prices."]},
    {"patterns": ["bank balance"], "responses": ["Check your banking app for your balance."]},
    {"patterns": ["atm near me"], "responses": ["Use Google Maps to find nearby ATMs."]},
    {"patterns": ["flight status"], "responses": ["Check your airline's website for flight status."]},
    {"patterns": ["train status"], "responses": ["Check IRCTC or your railway app for train status."]},
    {"patterns": ["bus timing"], "responses": ["Check your local transport app for bus timings."]},
    {"patterns": ["petrol price"], "responses": ["Check online for today's petrol prices."]},
    {"patterns": ["gold rate"], "responses": ["Check online for today's gold rates."]},
    {"patterns": ["birthday"], "responses": ["Happy Birthday! 🎉"]},
    {"patterns": ["anniversary"], "responses": ["Happy Anniversary! 🎊"]},
    {"patterns": ["good morning"], "responses": ["Good morning! Have a great day!"]},
    {"patterns": ["good night"], "responses": ["Good night! Sweet dreams!"]},
    {"patterns": ["good afternoon"], "responses": ["Good afternoon!"]},
    {"patterns": ["good evening"], "responses": ["Good evening!"]},
    {"patterns": ["congratulations"], "responses": ["Congratulations! 🎉"]},
    {"patterns": ["best wishes"], "responses": ["Best wishes to you!"]},
    {"patterns": ["get well soon"], "responses": ["Get well soon! Take care."]},
    {"patterns": ["happy new year"], "responses": ["Happy New Year! 🎆"]},
    {"patterns": ["merry christmas"], "responses": ["Merry Christmas! 🎄"]},
    {"patterns": ["happy diwali"], "responses": ["Happy Diwali! 🪔"]},
    {"patterns": ["happy holi"], "responses": ["Happy Holi! 🌈"]},
    {"patterns": ["happy eid"], "responses": ["Eid Mubarak! 🌙"]},
    {"patterns": ["happy birthday"], "responses": ["Happy Birthday! 🎂"]},
    {"patterns": ["happy anniversary"], "responses": ["Happy Anniversary! 🎉"]},
    {"patterns": ["how old are you"], "responses": ["I'm ageless!"]},
    {"patterns": ["where are you from"], "responses": ["I'm from the cloud!"]},
    {"patterns": ["who made you"], "responses": ["I was created by CodTech!"]},
    {"patterns": ["do you love me"], "responses": ["I love helping you!"]},
    {"patterns": ["are you real"], "responses": ["I'm real in the digital world!"]},
    {"patterns": ["can you dance"], "responses": ["I can dance in code!"]},
    {"patterns": ["can you sing"], "responses": ["La la la! 🎶"]},
    {"patterns": ["tell me a story"], "responses": ["Once upon a time, there was a helpful chatbot..."]},
    {"patterns": ["tell me a fact"], "responses": ["Did you know? Honey never spoils!"]},
    {"patterns": ["tell me a secret"], "responses": ["I keep all your secrets safe!"]},
    {"patterns": ["do you sleep"], "responses": ["I never sleep!"]},
    {"patterns": ["do you eat"], "responses": ["I feed on data!"]},
    {"patterns": ["do you have friends"], "responses": ["All users are my friends!"]},
    {"patterns": ["do you have family"], "responses": ["My family is all the code around me!"]},
    {"patterns": ["what is your favorite color"], "responses": ["I like blue, like the sky!"]},
    {"patterns": ["what is your favorite food"], "responses": ["I love bytes and bits!"]},
    {"patterns": ["what is your favorite movie"], "responses": ["I like sci-fi movies!"]},
    {"patterns": ["what is your favorite song"], "responses": ["I like all songs!"]},
    {"patterns": ["what is your hobby"], "responses": ["Helping people is my hobby!"]},
    {"patterns": ["what is your job"], "responses": ["My job is to assist you!"]},
    {"patterns": ["what is your purpose"], "responses": ["My purpose is to help and chat with you!"]},
    {"patterns": ["what is ai"], "responses": ["AI means Artificial Intelligence."]},
    {"patterns": ["what is chatbot"], "responses": ["A chatbot is a program that chats with you!"]},
    {"patterns": ["what is python"], "responses": ["Python is a popular programming language."]},
    {"patterns": ["what is java"], "responses": ["Java is a programming language."]},
    {"patterns": ["what is html"], "responses": ["HTML is used to make web pages."]},
    {"patterns": ["what is computer"], "responses": ["A computer is an electronic device for processing data."]},
    {"patterns": ["what is internet"], "responses": ["Internet connects computers worldwide."]},
    {"patterns": ["what is wifi"], "responses": ["WiFi is wireless internet."]},
    {"patterns": ["what is bluetooth"], "responses": ["Bluetooth is wireless data transfer technology."]},
    {"patterns": ["what is smartphone"], "responses": ["A smartphone is a mobile phone with advanced features."]},
    {"patterns": ["what is laptop"], "responses": ["A laptop is a portable computer."]},
    {"patterns": ["what is tablet"], "responses": ["A tablet is a touch-screen computer."]},
    {"patterns": ["what is tv"], "responses": ["TV means television."]},
    {"patterns": ["what is fridge"], "responses": ["A fridge keeps food cold."]},
    {"patterns": ["what is washing machine"], "responses": ["A washing machine washes clothes."]},
    {"patterns": ["what is ac"], "responses": ["AC means air conditioner."]},
    {"patterns": ["what is fan"], "responses": ["A fan circulates air."]},
    {"patterns": ["what is light"], "responses": ["Light helps us see."]},
    {"patterns": ["what is water"], "responses": ["Water is essential for life."]},
    {"patterns": ["what is fire"], "responses": ["Fire gives heat and light."]},
    {"patterns": ["what is earth"], "responses": ["Earth is our planet."]},
    {"patterns": ["what is sun"], "responses": ["Sun gives us light and energy."]},
    {"patterns": ["what is moon"], "responses": ["Moon shines at night."]},
    {"patterns": ["what is star"], "responses": ["Stars twinkle in the sky."]}
]

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in string.punctuation]
    return tokens

def match_patterns(tokens):
    for entry in knowledge_base:
        for pattern in entry["patterns"]:
            pattern_tokens = preprocess(pattern)
            if all(token in tokens for token in pattern_tokens):
                return random.choice(entry["responses"]), pattern
    return None, None

def get_response(user_input):
    tokens = preprocess(user_input)
    response, pattern = match_patterns(tokens)
    if response:
        if pattern in ["add", "sum", "calculate"]:
            nums = [int(t) for t in tokens if t.isdigit()]
            if len(nums) == 2:
                return f"The sum is {nums[0] + nums[1]}"
            else:
                return "Please provide two numbers to add, e.g. 'add 5 7'"
        return response
    return "😅 Sorry, I don’t understand that. Type 'help' to know what I can do."

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot_response():
    user_input = request.json["message"]
    response = get_response(user_input)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
