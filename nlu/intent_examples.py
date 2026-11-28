"""
intent_examples.py - example phrasings used to BUILD the classifiers.

IMPORTANT: these sentences are for building the rule-based patterns and the
embedding classifier only. The labelled TEST set (evaluation) must be
worded differently, otherwise the accuracy means nothing.

The out_of_scope examples include BOTH off-topic questions and Formula 1
questions the graph cannot answer (lap times, tyres, weather, news...).
That is what lets the embedding classifier call something out of scope
because it is CLOSE to those examples, not just far from everything else.
"""

EXAMPLES = {
    "driver_performance": [
        "How many podiums did Leclerc get in 2022?",
        "How many races has Alonso won in his career?",
        "How many points did Vettel score in 2013?",
        "What is Hamilton's average finishing position at Monza?",
        "Number of wins for Verstappen last season",
        "How many victories does Senna have at Monaco?",
        "Show me Raikkonen's results in 2007",
        "How many times did Bottas finish on the podium before 2020?",
    ],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?",
        "How many races did Ferrari win in 2004?",
        "What were McLaren's total points in 2012?",
        "How many times did Red Bull retire from a race in 2019?",
        "Which season did Mercedes score the most points?",
        "What is Renault's finishing rate over the last decade?",
        "Team wins for Lotus in the 1970s",
        "How often did Haas fail to finish between 2016 and 2022?",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Compare Hamilton and Rosberg as teammates",
        "Head to head between Vettel and Webber",
        "Who beat their teammate more often, Alonso or Massa?",
        "Hamilton vs Russell in the races they shared at Mercedes",
        "Which of the two, Leclerc or Sainz, was better at Ferrari?",
        "Did Perez outperform Verstappen at Red Bull?",
    ],
    "race_circuit_facts": [
        "Who won the 2019 German Grand Prix?",
        "Who was on the podium at the 2008 Monaco Grand Prix?",
        "How many Grands Prix have been held at Silverstone?",
        "Where is the Suzuka circuit located?",
        "Which country hosts the Interlagos circuit?",
        "Winner of the 2012 Brazilian Grand Prix",
        "When did Monza last host a race?",
        "Tell me about the Spa-Francorchamps circuit",
    ],
    "qualifying_grid": [
        "Which driver gained the most places from the grid at Monza in 2021?",
        "Who took pole position at the 2015 Hungarian Grand Prix?",
        "How many poles does Hamilton have?",
        "Who started from the front row in Spain in 2018?",
        "How many times did Gasly reach Q3 in 2020?",
        "What was Alonso's qualifying position in Monaco 2006?",
        "Biggest places gained from the starting grid at Silverstone",
        "How many pole positions did Senna take?",
    ],
    "pitstops_strategy": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
        "How many pit stops did Hamilton make in the 2019 British Grand Prix?",
        "Average number of stops per driver at Monaco in 2018",
        "Which team had the quickest pit stops in 2022?",
        "What was the slowest pit stop in Bahrain 2021?",
        "How many times did Verstappen pit at Spa in 2022?",
        "Show me the pit stop times for the 2020 Italian Grand Prix",
    ],
    "season_history": [
        "Which drivers changed teams between 2020 and 2021?",
        "Who led the championship in 2016?",
        "Who was the world champion in 2009?",
        "How many drivers raced in the 1995 season?",
        "Which drivers switched to Mercedes after 2012?",
        "List the drivers who took part in the 2014 season",
        "Who finished top of the points table in 2011?",
        "Which team did each driver move to in 2019?",
    ],
    "driver_profile": [
        "What nationality is Lando Norris?",
        "When was Fernando Alonso born?",
        "What is Verstappen's driver number?",
        "Which teams has Sebastian Vettel driven for?",
        "In which season did Hamilton make his debut?",
        "Where is Charles Leclerc from?",
        "What was Schumacher's last season in Formula 1?",
        "Which country was Alonso born in?",
        "In which city was Vettel born?",
        "What is Hamilton's date of birth?",
        "Where does Leclerc come from?",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix",
        "Will Hamilton finish on the podium at Silverstone?",
        "What are Leclerc's podium chances in Monaco?",
        "Can you predict if Verstappen gets a podium in Japan?",
        "How likely is Russell to finish top three at the next race?",
        "Podium probability for Sainz starting 5th at Monza",
        "Run the podium model for Alonso at Spa",
    ],
    "out_of_scope": [
        "What is the weather like in Cairo today?",
        "Who is the president of France?",
        "Give me a recipe for pasta",
        "What was Hamilton's fastest lap time at Silverstone?",
        "Which tyre compound did Verstappen use in the 2021 final?",
        "What is the latest Formula 1 news?",
        "How much money does Alonso earn per year?",
        "Tell me a joke",
        "Who won the football world cup?",
        "What is the capital of Egypt?",
        "How fast is a Formula 1 car on the straight?",
        "Who will win the championship this year?",
        "Will it rain during the race on Sunday?",
        "What is the weather forecast for the Monaco race weekend?",
        "Is it going to be sunny at the track?",
        "What is the lap record at Spa?",
        "Who set the quickest lap in the 2019 race?",
        "What was the best lap time of Verstappen in qualifying?",
        "How many laps is a race?",
        "What is the best restaurant near the circuit?",
        "How do I buy tickets for a Grand Prix?",
    ],
}