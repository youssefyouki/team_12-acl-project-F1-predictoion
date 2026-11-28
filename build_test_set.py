"""Writes intent_test_set.csv (run once:  python build_test_set.py).
Columns: question, intent, kind, previous_intent
  kind: normal | typo | short | two_drivers | f1_unanswerable | offtopic | follow_up
These questions are worded differently from nlu/intent_examples.py on purpose."""
import csv

N, T, S = "normal", "typo", "short"
ROWS = [
 # ---- driver_performance
 ("Tell me how many times Bottas has stood on the podium", "driver_performance", N),
 ("Total wins of Michael Schumacher in his career", "driver_performance", N),
 ("What was Alonso's points haul in 2005?", "driver_performance", N),
 ("Verstappen's average finishing position at Suzuka", "driver_performance", N),
 ("Did Raikkonen win any races in 2012?", "driver_performance", N),
 ("Count of Grand Prix victories for Ayrton Senna", "driver_performance", N),
 ("podiums by Sainz in 2023", "driver_performance", S),
 ("Hamiltn wins at Silverstone", "driver_performance", T),
 # ---- constructor_performance
 ("Which constructor had the best finishing rate in 2010?", "constructor_performance", N),
 ("How dependable were Ferrari's cars in 2018?", "constructor_performance", N),
 ("Total constructor points for Brabham in 1981", "constructor_performance", N),
 ("Number of DNFs for Alpine in 2022", "constructor_performance", N),
 ("How many wins did Lotus collect during the 1960s?", "constructor_performance", N),
 ("Red Bull constructor results 2021", "constructor_performance", S),
 ("Mclaren reliabilty between 2010 and 2015", "constructor_performance", T),
 # ---- head_to_head
 ("Between Prost and Senna at McLaren, who came out on top more frequently?", "head_to_head", "two_drivers"),
 ("Who had the upper hand, Vettel or Ricciardo, at Red Bull?", "head_to_head", "two_drivers"),
 ("Alonso against Hamilton in 2007, who was ahead in more races?", "head_to_head", "two_drivers"),
 ("Verstappen vs Perez", "head_to_head", "two_drivers"),
 ("Was Rosberg quicker than Hamilton over their time together?", "head_to_head", "two_drivers"),
 ("Out of Gasly and Albon, who finished in front more often at Red Bull?", "head_to_head", "two_drivers"),
 # ---- race_circuit_facts
 ("Who took the chequered flag at the 2011 Canadian Grand Prix?", "race_circuit_facts", N),
 ("Which drivers stood on the podium at the 2014 Abu Dhabi Grand Prix?", "race_circuit_facts", N),
 ("How many races took place at the Hungaroring?", "race_circuit_facts", N),
 ("In what country is Albert Park?", "race_circuit_facts", N),
 ("What city is the Marina Bay circuit in?", "race_circuit_facts", N),
 ("Number of Grands Prix at Imola", "race_circuit_facts", N),
 ("Who won Monza 2018", "race_circuit_facts", S),
 # ---- qualifying_grid
 ("Which driver started on pole at the 2019 Australian Grand Prix?", "qualifying_grid", N),
 ("Who climbed the most positions from their starting slot in Brazil in 2017?", "qualifying_grid", N),
 ("How many Q3 appearances did Norris make in 2021?", "qualifying_grid", N),
 ("Pole sitters at Baku", "qualifying_grid", S),
 ("Hamilton's total pole count", "qualifying_grid", S),
 ("Who qualified fastest in Barcelona in 2019?", "qualifying_grid", N),
 # ---- pitstops_strategy
 ("Which team was fastest in the pit lane in 2019?", "pitstops_strategy", N),
 ("How many times did Leclerc come into the pits at Monaco in 2021?", "pitstops_strategy", N),
 ("Quickest stop of the 2018 Singapore Grand Prix", "pitstops_strategy", N),
 ("Mean number of pit stops per car at Silverstone in 2015", "pitstops_strategy", N),
 ("Longest pit stop in the 2017 Mexican Grand Prix", "pitstops_strategy", N),
 ("Pit stop count for Alonso, Suzuka 2014", "pitstops_strategy", S),
 # ---- season_history
 ("Who won the drivers' title in 2007?", "season_history", N),
 ("Which drivers moved to a different team between 2018 and 2019?", "season_history", N),
 ("How many drivers took part in the 1985 championship?", "season_history", N),
 ("Who topped the standings at the end of 2013?", "season_history", N),
 ("Drivers who joined Ferrari after 2014", "season_history", N),
 ("2015 points leader", "season_history", S),
 # ---- driver_profile
 ("How old is Max Verstappen?", "driver_profile", N),
 ("What is Sergio Perez's nationality?", "driver_profile", N),
 ("Which number does Russell race with?", "driver_profile", N),
 ("In what year did Ricciardo first race in F1?", "driver_profile", N),
 ("List the teams Alonso has been part of", "driver_profile", N),
 ("Birthday of Lewis Hamilton", "driver_profile", S),
 # ---- podium_prediction
 ("Can Norris get on the podium at the next Grand Prix?", "podium_prediction", N),
 ("Forecast Russell's result at Spa 2023, podium or not?", "podium_prediction", N),
 ("What's the probability that Verstappen finishes in the top 3 in Brazil?", "podium_prediction", N),
 ("Will Alonso end up on the podium in Saudi Arabia?", "podium_prediction", N),
 ("Use the model to predict Piastri's podium chance in Hungary", "podium_prediction", N),
 ("podium odds Hamilton Monaco 2024", "podium_prediction", S),
 # ---- out_of_scope: off-topic
 ("What's the best pizza topping?", "out_of_scope", "offtopic"),
 ("Who is the current US president?", "out_of_scope", "offtopic"),
 ("Translate hello into Spanish", "out_of_scope", "offtopic"),
 ("Can you write me a poem about Monaco?", "out_of_scope", "offtopic"),
 ("What is the stock price of Ferrari?", "out_of_scope", "offtopic"),
 # ---- out_of_scope: Formula 1 questions the graph cannot answer
 ("How long is one lap of Silverstone in kilometres?", "out_of_scope", "f1_unanswerable"),
 ("What was Verstappen's fastest lap in Abu Dhabi 2021?", "out_of_scope", "f1_unanswerable"),
 ("Which tyres did the drivers use at the 2019 Monaco GP?", "out_of_scope", "f1_unanswerable"),
 ("How hot was it during the Bahrain race?", "out_of_scope", "f1_unanswerable"),
 ("Who is the team principal of Mercedes?", "out_of_scope", "f1_unanswerable"),
 ("How much does an F1 steering wheel weigh?", "out_of_scope", "f1_unanswerable"),
 ("Show the sector times of Hamilton at Spa", "out_of_scope", "f1_unanswerable"),
]
FOLLOW_UPS = [
 ("And what about 2018?", "driver_performance", "driver_performance"),
 ("How about Ferrari?", "constructor_performance", "constructor_performance"),
 ("Same for Monza", "qualifying_grid", "qualifying_grid"),
 ("What about Alonso?", "driver_profile", "driver_profile"),
]

with open("intent_test_set.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["question", "intent", "kind", "previous_intent"])
    for q, i, k in ROWS:
        w.writerow([q, i, k, ""])
    for q, i, prev in FOLLOW_UPS:
        w.writerow([q, i, "follow_up", prev])
print(len(ROWS) + len(FOLLOW_UPS), "questions written to intent_test_set.csv")
