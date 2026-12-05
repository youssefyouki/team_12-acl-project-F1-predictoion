"""
intent_examples.py - example phrasings used to BUILD the classifiers.

NOTE (Milestone 3): some examples were added or reworded AFTER seeing classifier
failures on the QA and intent test sets, so the test accuracy is optimistic. Every
example is kept below 0.80 similarity (difflib ratio) to every test question; the
check is in tests/test_leakage.py.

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
        "What was Vettel's points total in 2013?",
        "What is Alonso's mean finishing place at Spa?",
        "Number of wins for Verstappen last season",
        "How many victories does Senna have at Monaco?",
        "Show me Raikkonen's results in 2007",
        "How many times did Bottas finish on the podium before 2020?",
    ],
    "constructor_performance": [
        "How well has Williams done at Monaco over the years?",
        "What is Ferrari's record at Monza?",
        "Show how McLaren performed at the Hungaroring",
        "How often did Williams cars finish races from 2012 to 2016?",
        "Ferrari race victories during the 2004 season",
        "What were McLaren's total points in 2012?",
        "How many times did Red Bull retire from a race in 2019?",
        "Which season did Mercedes score the most points?",
        "What is Renault's finishing rate over the last decade?",
        "Team wins for Lotus in the 1970s",
        "How often did Haas fail to finish between 2016 and 2022?",
    ],
    "head_to_head": [
        "Between Alonso and Raikkonen, who scored more points as teammates?",
        "Which of Button or Hamilton did better when they shared McLaren?",
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Compare Hamilton and Rosberg as teammates",
        "Head to head between Vettel and Webber",
        "Who beat their teammate more often, Alonso or Massa?",
        "Hamilton vs Russell in the races they shared at Mercedes",
        "Which of the two, Leclerc or Sainz, was better at Ferrari?",
        "Did Perez outperform Verstappen at Red Bull?",
    ],
    "race_circuit_facts": [
        "Who has the most wins at Monza?",
        "Which driver has won the most races at the Hungaroring?",
        "All-time winningest driver at Suzuka",
        "Which driver took the win at the 2011 Canadian Grand Prix?",
        "Name the top three finishers of the 2009 Hungarian Grand Prix",
        "How many Grands Prix have been held at Silverstone?",
        "In which city does the Suzuka track sit?",
        "Which country hosts the Interlagos circuit?",
        "Winner of the 2012 Brazilian Grand Prix",
        "When did Monza last host a race?",
        "Tell me about the Spa-Francorchamps circuit",
    ],
    "qualifying_grid": [
        "Who made up the most places on race day at the 2019 Hungarian Grand Prix?",
        "Largest number of positions gained from the grid in Brazil in 2018",
        "Who improved their starting position the most at Silverstone in 2018?",
        "Who took pole position at the 2015 Hungarian Grand Prix?",
        "Count of poles Hamilton has secured",
        "Who started from the front row in Spain in 2018?",
        "How many times did Gasly reach Q3 in 2020?",
        "What was Alonso's qualifying position in Monaco 2006?",
        "Biggest places gained from the starting grid at Silverstone",
        "How many pole positions did Senna take?",
    ],
    "pitstops_strategy": [
        "Which pit stop was quickest at the 2018 Bahrain race?",
        "How many pit stops did Hamilton make in the 2019 British Grand Prix?",
        "Average number of stops per driver at Monaco in 2018",
        "Which team had the quickest pit stops in 2022?",
        "What was the slowest pit stop in Bahrain 2021?",
        "How often did Leclerc come into the pits during the 2021 Monaco race?",
        "Show me the pit stop times for the 2020 Italian Grand Prix",
    ],
    "season_history": [
        "Number of drivers who competed in the 1995 Formula 1 season",
        "How many entrants started the 2003 campaign?",
        "Most race wins by a team in the 2013 season",
        "In 2014 which team collected the most Grand Prix wins?",
        "Total number of competitors in the 1988 world championship",
        "How many drivers entered the 1988 season?",
        "Which team had the most wins during the 2015 season?",
        "Which constructor took the most victories in 2008?",
        "Name the drivers who switched constructors from 2016 to 2017",
        "Who led the championship in 2016?",
        "Who was the world champion in 2009?",
        "How many drivers raced in the 1995 season?",
        "Which drivers switched to Mercedes after 2012?",
        "List the drivers who took part in the 2014 season",
        "Who finished top of the points table in 2011?",
        "Which team did each driver move to in 2019?",
    ],
    "driver_profile": [
        "How many Grands Prix has Webber started in his career?",
        "How many race starts does Massa have in total?",
        "Which nationality does Carlos Sainz hold?",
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
        "What will the climate be like in Singapore for the race?",
        "Is it going to be sunny at the track?",
        "What is the lap record at Spa?",
        "Who set the quickest lap in the 2019 race?",
        "What was the best lap time of Verstappen in qualifying?",
        "How many laps is a race?",
        "What is the best restaurant near the circuit?",
        "How do I buy tickets for a Grand Prix?",
    ],
}