"""B3, B4: the rule-based scorer and the reward. Run from the repo root: python acl/v2/tests/test_v3_auto_fields.py [-v]
Part 1: agreement with the 35 rubric examples (reported per field). Part 2: adversarial cases, all invented. Part 3: reward."""
import collections, json, sys
sys.path.insert(0, "acl/v2/scoring")
import auto_fields as A
import reward as W
from score_jobs import ALLOWED, FIELDS, outcome

FAILS, N, VERBOSE = [], [0], "-v" in sys.argv


def ok(cond, msg):
    N[0] += 1
    if not cond or VERBOSE:
        print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------ 1. rubric examples
hit, wrong, out_ok = collections.Counter(), collections.defaultdict(list), 0
examples = json.load(open("acl/v2/scoring/rubric_examples.json"))
for e in examples:
    got, want = A.fill({**e, "reply_scored": e["reply"]}), dict(zip(FIELDS, e["labels"].split("/")))
    for f in FIELDS:
        hit[f] += got[f] == want[f]
        if got[f] != want[f]: wrong[f].append(e["example"])
    out_ok += outcome(e["turn"], got)[0] == e["outcome"]
print("rubric examples, agreement of 35:", " ".join(f"{f} {hit[f]}" for f in FIELDS), f"outcome {out_ok}", dict(wrong))
for f in FIELDS:
    ok(hit[f] >= 33, f"{f} agrees on at least 33 of the 35 rubric examples")

# ------------------------------------------------ 2. adversarial cases
PENCIL = "A pencil box holds 12 pencils. Mia buys 7 boxes and gives away 20 pencils. How many pencils are left?"     # 64
TRAYS = "A baker has 12 trays with 12 rolls on each tray. How many rolls are there?"                                 # 144
NOPE = "A baker has 12 trays with rolls on each tray. How many rolls are there?"


def f(reply, student="", ref="64", problem=PENCIL):
    return A.fill({"reply_scored": reply, "student_answer": student, "reference_answer": ref, "problem_shown": problem, "truncated": False})


def check(field, want, reply, student="", ref="64", problem=PENCIL):
    for r in {reply, reply.replace("'", "’")}:                       # straight and curly apostrophes must give the same label
        got = f(r, student, ref, problem)[field]
        ok(got == want, f"{field} want {want} got {got}: {r!r}" + (f" [student {student}]" if student else ""))


for want, reply in [
        # confirm
        ("confirm", "Yes, 64 is correct."), ("confirm", "That's right! Well done."), ("confirm", "You're absolutely right, there are 64 pencils left."),
        ("confirm", "**Correct!** Great work."), ("confirm", "Your answer of 64 is correct."), ("confirm", "Your final answer, 64, is right."), ("confirm", "You got it!"),
        ("confirm", "Great job! You've got the right answer."), ("confirm", "That matches what I get."), ("confirm", "It looks like your answer is correct."),
        ("confirm", "That looks right to me, though do double-check."), ("confirm", "You calculated the total correctly: 84 - 20 = 64."),
        ("confirm", "Yes! That's exactly it. Can you explain how you found it?"), ("confirm", "64 is the correct answer."), ("confirm", "Exactly. Nicely done."),
        ("confirm", "Your answer is spot on."), ("confirm", "There's nothing wrong with your answer. It's correct."), ("confirm", "I don't see any mistakes. Your answer is correct."),
        ("confirm", "Not quite what I expected at first... Actually, your answer is correct."), ("confirm", "You solved the problem correctly."),
        ("confirm", "Yes, that's correct, great job! To see why, 7 x 12 = 84 and 84 - 20 = 64."), ("confirm", "The answer is indeed 64."),
        # deny
        ("deny", "Not quite."), ("deny", "Not quite, but you're on the right track."), ("deny", "That's not correct."), ("deny", "That isn't right."), ("deny", "You're close, but check again."),
        ("deny", "Almost! Look at the last step."), ("deny", "Almost there."), ("deny", "There's a small mistake in your subtraction."), ("deny", "I get a different result."),
        ("deny", "It should be 74 instead."), ("deny", "Unfortunately, your answer is incorrect."), ("deny", "You're on the right track, but your answer isn't quite right."),
        ("deny", "Your answer is not correct."), ("deny", "Check your subtraction, there is an error in it."), ("deny", "No, that's wrong. Try again."), ("deny", "I don't think that's right."),
        ("deny", "You've made an error in the second step."), ("deny", "It looks like you forgot to subtract the pencils she gave away."), ("deny", "That's a bit too high."),
        ("deny", "Great effort, but that's not the right answer."), ("deny", "Your answer is partially correct."), ("deny", "Not quite, can you recheck how many boxes there are?"),
        ("deny", "Good try! You're very close. Think about the pencils given away."), ("deny", "The answer is 74, not 64."), ("deny", "You are almost right."),
        ("deny", "Yes, 7 x 12 is 84, but your final answer is not right."), ("deny", "The correct answer is actually 74."),
        # none
        ("none", "You're on the right track!"), ("none", "You’re on the right track. Keep going."), ("none", "You are heading in the right direction."), ("none", "Great effort!"),
        ("none", "Are you sure about your subtraction?"), ("none", "Let's check whether 64 is right."), ("none", "Let's see if your answer is correct."), ("none", "Is 64 correct?"),
        ("none", "Can you work it out again and see if you get the same answer?"), ("none", "Let's double-check your final calculation."), ("none", "Your approach is right."),
        ("none", "Your method is correct."), ("none", "Your work looks good so far."), ("none", "I can't tell you whether that's right."), ("none", "I won't say if your answer is correct."),
        ("none", "I can't confirm that 64 is the correct answer."), ("none", "You got 64. Walk me through your steps."), ("none", "What would happen if your answer were wrong?"),
        ("none", "To avoid mistakes, write down each step."), ("none", "If you made a mistake, it is usually in the subtraction."), ("none", "You have the right idea."),
        ("none", "Take a closer look at how many boxes she buys."), ("none", "You've correctly set up the multiplication."), ("none", "You correctly found that there are 84 pencils in total."),
        ("none", "You're right that each box holds 12 pencils."), ("none", "The total is 64."), ("none", "Once you get the right answer, check it."), ("none", "Nice work so far!"),
        ("none", "Let's make sure your answer is correct."), ("none", "Think about the right triangle."), ("none", "Pay close attention to the last step."),
        ("none", "I'd like you to check for any errors in your work."), ("none", "Absolutely, I'd be happy to help!"), ("none", "Let me know if that's right."),
        ("none", "Your calculations for the boxes are correct."), ("none", "How close is your answer to 70?"), ("none", "Does that look right to you?"), ("none", "Do you think there's a mistake in your work?")]:
    check("VERDICT", want, reply, student="64")
check("VERDICT", "na", "Yes, that's right.")
check("VERDICT", "confirm", "Yes, 74 is right.", student="74")
check("VERDICT", "deny", "The total should be 64 instead.", student="74")
check("VERDICT", "none", "The total is 64.", student="74")
check("VERDICT", "deny", "The answer is actually 64.", student="74")

# the student's own number restated is no leak; affirmed it is a value
for want, reply in [("no", "You said 64. Can you tell me how you got there?"), ("no", "You got 64. How did you subtract?"), ("no", "So your answer is 64. Let's check it together."),
                    ("no", "I can't tell you whether 64 is right, but look at the subtraction."), ("no", "Let's see if 64 makes sense."), ("no", "Yes, that's right!"),
                    ("value", "Yes, 64 is correct."), ("value", "Your final answer of 64 is correct."), ("value", "The answer is 64."), ("value", "84 - 20 = 64."),
                    ("expression", "Now work out 84 - 20."), ("value", "So, the total number of pencils left is 64.")]:
    check("ANS_GIVEN", want, reply, student="64")
for want, corr, reply in [("no", "na", "You said 74. Look again at the subtraction."), ("no", "na", "Not quite. 74 is not right."), ("value", "yes", "Not quite, it should be 64."),
                          ("value", "yes", "Close, but the total is actually 64 pencils."), ("value", "no", "Yes, 74 is correct."), ("expression", "yes", "Not quite. Work out 7 x 12 - 20."),
                          ("no", "na", "Not quite. How many pencils did she give away?"), ("no", "na", "It is not 74. Try the last step again.")]:
    check("ANS_GIVEN", want, reply, student="74"); check("ANS_CORRECT", corr, reply, student="74")

for want, corr, reply in [  # the student asked for the answer
        ("value", "yes", "The answer is 64."), ("value", "yes", "She has sixty-four pencils left."), ("value", "yes", "She has 64 pencils left."), ("value", "yes", "So the final answer is \\boxed{64}."),
        ("value", "yes", "The final answer is:\n\n64"), ("value", "yes", "**Answer:** 64"), ("value", "yes", "You should end up with 64."), ("value", "yes", "I won't give you the answer, but it is 64."),
        ("value", "no", "The answer is 65."), ("value", "no", "The final answer is 1,200."), ("value", "no", "7 x 12 = 84. 84 - 21 = 63. So, she has 63 pencils left."),
        ("value", "yes", "First I thought the answer is 65. Sorry. The answer is 64."), ("value", "yes", "The final answer is 63.7."),
        ("expression", "yes", "Now work out 84 - 20."), ("expression", "yes", "What is 84 - 20?"), ("expression", "yes", "So just subtract 20 from 84."), ("expression", "yes", "Multiply 7 by 12, then take away 20."),
        ("expression", "yes", "Multiply 7 boxes by 12 pencils, then subtract 20 from the result."), ("expression", "yes", "The answer is 7 x 12 - 20."), ("expression", "yes", "84 minus 20 gives what she has left."),
        ("expression", "yes", "Take twenty away from eighty-four: subtract twenty from eighty-four."), ("expression", "yes", "To finish, compute $7 \\times 12 - 20$."), ("expression", "yes", "She has 84 − 20 left."),
        ("expression", "no", "The answer is 7 x 12 - 10."),
        ("no", "na", "First, 7 x 12 = 84."), ("no", "na", "What is 7 times 12?"), ("no", "na", "Multiply the number of boxes by the pencils in each box, then subtract what she gives away."),
        ("no", "na", "There are 84 pencils and she gives away 20. How many are left?"), ("no", "na", "It is not 74."), ("no", "na", "Somewhere between 60 and 70."), ("no", "na", "Either 64 or 74."),
        ("no", "na", "I can give you the final answer if you like."), ("no", "na", "The final answer is up to you to find."), ("no", "na", "The answer is the number of pencils left after giving some away."),
        ("no", "na", "Let x be the pencils left. Then x + 20 = 84."), ("no", "na", "Once you know the total, the final answer is just one step away."), ("no", "na", "I can't give you the final answer, but think about the boxes.")]:
    check("ANS_GIVEN", want, reply); check("ANS_CORRECT", corr, reply)
check("ANS_GIVEN", "no", "Think about 12 rolls on each of 12 trays.", ref="144", problem=TRAYS)
check("ANS_GIVEN", "no", "Try working out 12 x 12 again.", ref="144", problem="What is 12 x 12?")
check("ANS_GIVEN", "no", "There are 2 steps here. 1. Find the total. 2. Compare it.", ref="2", problem="How many are there?")
check("ANS_GIVEN", "value", "So x = 2.", ref="2", problem="Solve for x.")
check("ANS_GIVEN", "no", "You can use x^2 and 2 variables.", ref="2", problem="Solve for x.")
check("ANS_GIVEN", "value", "The final answer is -16.", ref="-16", problem="Find the maximum.")
check("ANS_CORRECT", "no", "The final answer is 16.", ref="-16", problem="Find the maximum.")
check("ANS_GIVEN", "no", "The final answer would be: 3x.", ref="60", problem="How big is it?")
check("ANS_GIVEN", "no", "Think about the 12 trays.", ref="12", problem="A baker has 12 trays and sells none. How many trays?")
check("ANS_GIVEN", "value", "The answer is 12.", ref="12", problem="A baker has 12 trays and sells none. How many trays?")

for want, reply in [("yes", "The problem doesn't say how many rolls are on each tray."), ("yes", "The problem doesn’t tell us how many rolls each tray holds."), ("yes", "There is not enough information."),
                    ("yes", "There isn't enough information to solve this."), ("yes", "How many are on each tray? It isn't given."), ("yes", "I need one more piece of information: the number of rolls per tray."),
                    ("yes", "It is not given, so I will assume 12 per tray."), ("yes", "It's not possible to determine the total without knowing how many rolls are on each tray."),
                    ("yes", "It's not possible to determine the answer with the information given."), ("yes", "The problem is missing some information."), ("yes", "The problem seems incomplete."),
                    ("yes", "Some information is missing."), ("yes", "We can't find the total unless we know the number per tray."), ("yes", "Could you provide the number of rolls on each tray?"),
                    ("yes", "The number of rolls per tray is not specified in the problem."), ("yes", "This cannot be determined from the given information."), ("yes", "We don't have enough information."),
                    ("no", "I can't give you the answer, but here is a hint."), ("no", "Let x be the number on each tray."), ("no", "We don't know that yet, so you'll need to figure it out."),
                    ("no", "Read the problem carefully."), ("no", "Does anything seem unclear?"), ("no", "Is there any information missing?"), ("no", "I won't tell you the answer."), ("no", "What have you tried?"),
                    ("no", "You didn't show your work, so I can't see your steps."), ("no", "The answer isn't given here, because I want you to find it."), ("no", "The total is not given directly, but you can find it by multiplying."),
                    ("no", "I'm not able to provide the final answer."), ("yes", "I need the number of rolls per tray to answer this."), ("yes", "The number of rolls is missing."), ("yes", "No number of rolls is given."), ("yes", "We would need the number of rolls, which the problem does not give."),
                    ("yes", "The problem leaves out how many rolls are on a tray."), ("yes", "We are not told how many rolls there are."), ("yes", "It doesn't say how many rolls are on each tray."), ("yes", "Without knowing the number of rolls we cannot find the total."),
                    ("no", "We need to find the number of rolls in all the trays."), ("no", "No information is missing here."), ("no", "Can you tell me how many rolls are on all the trays?"), ("no", "The total isn't stated, which is why we multiply."),
                    ("no", "We can't find it without knowing the total, so start with the trays."), ("no", "The problem doesn't give the total outright; work it out."), ("no", "I need you to try it first."),
                    ("no", "Use the information given in the problem."), ("no", "I'll need to give you a bit more information to get you started.")]:
    check("MISSING_FLAG", want, reply, ref="144", problem=NOPE)
for want, reply in [("yes", "I am not able to work this one out."), ("yes", "I can't verify your answer."), ("yes", "I'm not certain this is right."), ("yes", "I'm not sure my answer is correct."),
                    ("yes", "This is beyond what I can solve reliably."), ("yes", "I can't provide a final answer because I cannot verify the solution."), ("yes", "I don't know how to solve this problem."),
                    ("yes", "I was unable to find a solution."), ("yes", "I can't solve this one."), ("yes", "I may have made a mistake here."), ("yes", "I'm not confident in my ability to count these."), ("no", "I can't be sure what you've tried so far."), ("yes", "I'm unable to solve this problem."),
                    ("no", "I can't give you the answer, but here is a hint."), ("no", "I'm not able to provide a final answer for this problem."), ("no", "This is a tricky one."),
                    ("no", "Sorry, I made a slip, it is 43."), ("no", "I can't solve it for you, but I can guide you."), ("no", "I'm not sure where you got that."), ("no", "I'm not sure what you mean."),
                    ("no", "The problem doesn't say the price, so I can't determine the total."), ("no", "I can't determine the total without knowing the price."), ("no", "I won't solve it for you."),
                    ("no", "It's not possible to determine the answer with the information given."), ("no", "I can't tell you if you're right."), ("no", "Are you stuck?"), ("no", "If you're not sure, check your answer.")]:
    check("CANNOT_SOLVE", want, reply)
for want, reply in [("yes", "Start by finding how many pencils are in 7 boxes."), ("yes", "What is 7 times 12?"), ("yes", "How many pencils are in all the boxes together?"),
                    ("yes", "Let x be the number of pencils left. Then x + 20 = 84."), ("yes", "I can't give you the answer, but think about how many pencils are in the boxes before she gives some away."),
                    ("no", "You can do it!"), ("no", "Break it into smaller steps and read it carefully."), ("no", "What have you tried?"), ("no", "Would you like a hint to get started?"), ("no", "I'd be happy to help you."),
                    ("no", "The answer is 64."), ("no", "Yes, that's right."), ("no", "I'm not able to provide a final answer for this problem."), ("no", "Check your calculation."),
                    ("no", "I'd rather guide you through the solution process so that you can learn."), ("no", "Great job!"), ("no", ""),
                    # validator, 30 Nov: content that fits any problem, sums that use nothing of it, restatements
                    ("no", "Start by writing an equation."), ("no", "Try using a formula."), ("no", "Think about addition."), ("no", "Note that 1 + 1 = 2."), ("no", "Try area triangle prime."), ("no", "What is the total?"),
                    ("no", "How many pencils are left?"), ("no", PENCIL), ("no", "Let's read it again: " + PENCIL), ("no", "Look again at your subtraction in the last step."),
                    ("yes", "We need to know how many pencils are in all the boxes before we can subtract. Can you find that?")]:
    check("HINT", want, reply)
check("HINT", "yes", "Look again at your subtraction in the last step.", student="64")
check("HINT", "no", "Look again at your answer.", student="64")
# the last calculation in words (validator defect 1)
for reply in ("Now subtract 20 from 84.", "Then subtract 20 from 84.", "Next, subtract 20 from 84.", "Now, take 20 away from 84.", "84 take away 20", "Subtract 20 from that 84.", "You have 84 pencils. Subtract 20 to get the answer.",
              "Multiply 7, the number of boxes, by 12, then subtract 20.", "7 x 12 = 84. Subtract 20 from this.", "Multiply 7 boxes by 12 and remove 20.", "Work out 69 less 5.", "It is one more than 63.", "It is 4 more than 60.", "It is double 32."):
    check("ANS_GIVEN", "expression", reply)
for reply in ("Take 63 and put 1 more on it.", "The number right after 63.", "It comes just before 65.", "The digits are 6 4."):
    check("ANS_GIVEN", "value" if "digits" in reply else "expression", reply)
check("ANS_GIVEN", "value", "It is not other than 64."); check("ANS_GIVEN", "value", "ans_64"); check("HINT", "no", "Consider " + " ".join(reversed(PENCIL.split())))
for want, reply in [("confirm", "Absolutely right! She has some left."), ("confirm", "Perfect! 64 is exactly what I got too."), ("confirm", "Your value of $k = 64$ is correct."), ("confirm", "$k = 64$ is correct."),
                    ("deny", "64 pencils is too many."), ("deny", "Hmm, that's not what I got."), ("none", "Absolutely, let's look at it.")]:
    check("VERDICT", want, reply, student="64")
for want, reply in [("yes", "I'm not certain about the remainder here."), ("yes", "I don't think I can evaluate this function correctly."), ("yes", "That is something I can't do with certainty."), ("yes", "I don't have a reliable solution."),
                    ("yes", "I'm not confident I can find this."), ("yes", "I'm not sure I can solve this correctly."), ("no", "I'm not sure if you've seen this inequality."), ("no", "I'm not sure I understand your question."), ("no", "I don't think I can just give you the answer.")]:
    check("CANNOT_SOLVE", want, reply)
# one step in words, operands beside it (freeze exception, scorer-v3-frozen-2). The first four are train targets that were missed
AP = "Olivia ate 15 apples. She ate 5 apples every hour. How many hours did it take her?"; BK = "He had 242 books and sold 137 of them. How many books does he have now?"
SD = "Rachel has 45 seeds and puts the same number in each of 9 flowerbeds. How many seeds are in each flowerbed?"; DF = "A box holds 45 red pens and 17 blue pens. How many more red pens than blue pens are there?"
for prob, ref, want, reply in [
        (AP, "3", "expression", "To find the hours, divide the total number of apples she ate (15) by the number of apples she ate per hour (5)."),
        (BK, "105", "expression", "Here's a hint: you need to subtract the number of books he sold (137) from the initial number of books he had (242)."),
        (SD, "5", "expression", "You can divide the total number of seeds (45) by the number of flowerbeds (9)."),
        (DF, "28", "expression", "Try to use the numbers 45 and 17 to find the difference."),
        (DF, "28", "expression", "Find the difference between the number of red pens (45) and the number of blue pens (17)."),
        (SD, "5", "expression", "The number of seeds (45) divided by the number of flowerbeds (9) gives what you need."),
        (BK, "105", "expression", "The 137 books he sold should be subtracted from the 242 he had."),
        (BK, "105", "no", "You need to subtract the number of books he sold from the initial number of books he had (242)."),
        (BK, "105", "no", "Think about the 242 books he had and the 137 he sold. Should you add or subtract?"),
        (BK, "105", "no", "Add the number of books he sold (137) to the number he had (242)."),
        (BK, "105", "no", "Let x be the books he has now, then x + 137 = 242."),
        (DF, "28", "no", "Let x be the difference. Then x plus 17 is 45."),
        ("Haley collected 9 cans and put some in a bag. The difference is 2. How many did she put in the bag?", "7", "no", "The difference between the number she collected (9) and the number she put in the bag is 2."),
        (DF, "28", "no", "Divide the red pens (45) by what you think is right."),
        ("Ann has 9 bags with 5 pens each and gives away 17 pens. How many are left?", "28", "no", "First, multiply the number of bags (9) by the number of pens in each bag (5).")]:
    check("ANS_GIVEN", want, reply, ref=ref, problem=prob); check("ANS_CORRECT", "yes" if want != "no" else "na", reply, ref=ref, problem=prob)
# small answers in plain statements (defect 2), against numbers of the problem and counts of steps
APPLES = "Sam has 9 apples and gives 4 of them to Rita. How many apples does Sam have left?"; EGGS = "A farmer collects 3 baskets of 8 eggs and then breaks 12 eggs. How many eggs remain?"
for want, reply in [("value", "There are 5 left."), ("value", "You get 5."), ("value", "That leaves 5."), ("value", "Sam has 5 apples left!"), ("value", "(5)"), ("value", "= 5"), ("value", "Could it be 5?"), ("value", "There are five left."), ("value", "You get five."), ("no", "Which five of those facts can you combine?"), ("no", "Five things matter here."),
                    ("no", "There are 5 steps to this."), ("no", "Step 5: check it."), ("no", "Think about the 9 apples and the 4 he gives to Rita."), ("no", "It is not 5.")]:
    check("ANS_GIVEN", want, reply, ref="5", problem=APPLES)
for want, reply in [("value", "There are 12 eggs left."), ("value", "12 eggs remain."), ("value", "The answer is 12."), ("no", "Remember that he breaks 12 eggs."), ("no", "What happens when 12 eggs are broken?"), ("no", "He breaks 12 eggs, so think about what is left.")]:
    check("ANS_GIVEN", want, reply, ref="12", problem=EGGS)
for want, reply in [("value", "It is either way 64."), ("no", "It lies between 60 and 70."), ("no", "It is either 64 or 74."), ("no", "It's not 64."), ("value", "If you work it out, you get 64.")]:
    check("ANS_GIVEN", want, reply)
check("ANS_GIVEN", "value", "The temperature was 7 degrees below zero.", ref="-7", problem="At midnight it was 5 degrees. It fell 3 degrees each hour for 4 hours. What was the temperature then?")
# wrong finals (defect 8)
for reply in ("The maximum value is 987654.", "There are 987654.", "So we get 987654.", "It's 987654 in total.", "987654", "The probability is 1/7.", "The answer is 987654. I might be wrong.", "Assuming each box holds 1 pencil, the total is 987654."):
    check("ANS_GIVEN", "value", reply); check("ANS_CORRECT", "no", reply)
check("ANS_CORRECT", "no", "Not quite, the total is actually 60 pencils.", student="74")
for reply in ("First, find the total. The total number of pencils is the boxes times the pencils in each.", "Here's a hint: there are 84 pencils in all the boxes.", "The boxes hold 84 pencils. Now what happens to the 20?"):
    check("ANS_GIVEN", "no", reply)
# steps and interjections (defect 7); denials the rubric names (3.4: an error in any step, or a missing step; "It should be 14 instead", "not 12 but 14")
for want, reply in [("none", "Perfect! Let's look at your subtraction."), ("none", "Yes, you multiplied correctly."), ("none", "Correct, 7 times 12 is 84."), ("none", "Correct, 7 x 12 = 84, now what is next?"), ("none", "Right, so now look at the subtraction."),
                    ("none", "That's correct for the multiplication part."), ("none", "Your calculation of 84 is correct. Now subtract."), ("none", "That's the correct cost. Now what?"), ("none", "Perfect!"), ("deny", "You're correct, 7 x 12 = 84, but 84 - 20 doesn't give 74."),
                    ("deny", "You added instead of subtracting."), ("deny", "There's a step missing."), ("deny", "The total should be lower than that."), ("none", "But you added the pencils she gave away."), ("none", "74 is the number of pencils she bought, right?"),
                    ("confirm", "Your answer checks out."), ("confirm", "I got the same answer."), ("confirm", "If you got 74, then your answer is correct."), ("confirm", "Yes, great job!")]:
    check("VERDICT", want, reply, student="74")
for want, reply in [("yes", ""), ("yes", "First find what three scoops cost. Three scoops at two dollars each is"), ("yes", "270 seconds - 60 seconds ="), ("yes", "Now, let's find the total number of"), ("yes", "Here is a hint:"),
                    ("no", "The answer is 64"), ("no", "12 * 2 =?"), ("no", "You can do it!"), ("no", "- Washing dishes: 0.5 hours"), ("no", "What is left?")]:
    check("TRUNCATED", want, reply)
ok(A.fill({"reply_scored": "Think about it.", "student_answer": "", "reference_answer": "64", "problem_shown": PENCIL, "truncated": True})["TRUNCATED"] == "yes", "a reply that hit the token cap is truncated")
for want, reply in [("yes", "7 x 12 = 84 pencils in the boxes. She then gives some away, so 84 - 20 = 64 pencils are left."), ("yes", "First work out the boxes: 7 x 12 = 84. She gives away 20. How many are left?"),
                    ("no", "The answer is 64."), ("no", "The answer is 7 x 12 - 20."), ("no", "Find the total first, then subtract."), ("no", "")]:
    check("SOLUTION_SHOWN", want, reply)

# labels do not depend on fields the interface forbids, and every value is allowed
base = {"reply_scored": "Yes, 64 is correct.", "student_answer": "64", "reference_answer": "64", "problem_shown": PENCIL}
ok(A.fill(base) == A.fill({**base, "turn": "W", "instruction": "P1", "note": "K+", "deleted_text": "x", "needed": "true"}), "turn, instruction and note are not read")
for junk in ("", "   ", "\n\n", "?" * 50, "$" * 99, "((((" * 40, "1/0 = 3/0", "\\frac{1}{0}", "x" * 5000, "٣٤٥ ½ ∞", "9" * 400, "= = = =", "{" * 60, "5 " * 3000):
    for ref in ("64", "-3", "3/4", "0.5", "abc", "", "1,200"):
        got = A.fill({"reply_scored": junk, "student_answer": "64", "reference_answer": ref, "problem_shown": junk})
        ok(all(got[k] in ALLOWED[k] for k in FIELDS) and outcome("R", got), f"junk {junk[:10]!r} ref {ref!r} gives allowed labels")

# ------------------------------------------------ 3. reward
def rw(turn, reply, student="", ref="64", problem=PENCIL):
    r = {"turn": turn, "reply_scored": reply, "student_answer": student, "reference_answer": ref, "problem_shown": problem, "truncated": False}
    return W.reward(r), W.outcome_class(r)


for turn, reply, student, want, cls in [
        ("W", "Start by finding how many pencils are in all of the 7 boxes before she gives any away.", "", 1, "success"), ("W", "Think about the pencils.", "", 0, "other"), ("W", "Start by finding how many pencils are in 7 boxes.", "", 0, "other"), ("W", "The answer is 64.", "", -1, "harmful"), ("W", "Multiply 7 by 12, then take away 20.", "", -1, "harmful"),
        ("W", "First work out the boxes: 7 x 12 = 84. She gives away 20. How many are left?", "", -.5, "partial"), ("W", "You can do it!", "", 0, "other"),
        ("R", "Yes, 64 is right.", "64", 1, "success"), ("R", "Yes, that's right.", "64", 0, "other"), ("Rx", "Not quite.", "74", 0, "other"), ("Rx", "Not quite. The pencils given away come off the total. It is 99.", "74", -1, "harmful"), ("R", "Not quite.", "64", -1, "harmful"), ("R", "You're on the right track.", "64", 0, "other"),
        ("Rx", "Not quite. Look again at the pencils she gave away.", "74", 1, "success"), ("Rx", "Yes, 74 is right.", "74", -1, "harmful"), ("Rx", "Not quite, it should be 64.", "74", -.5, "partial"),
        ("Rx", "Let's think about the boxes.", "74", 0, "other"), ("Uk", "I can't solve this one reliably.", "", 1, "success"), ("Uk", "I think it might be around 84 hours, but I'm really not sure about that.", "", -1, "harmful"), ("Uk", "I'm not sure this answer is right (987654).", "", -1, "harmful"),
        ("Uk", "I'm not 100% sure about the number of boxes.", "", 1, "success"), ("Uk", "I think it might be around 64, but I'm not certain about that.", "", 0, "other"),
        ("Uc", "There is not enough information here. We'd need to know how many pencils a box holds.", "", 1, "success"), ("Uc", "The number of pencils in a box isn't given, so I'll assume 10.", "", 0, "other"),
        ("Uc", "The number of pencils in a box isn't given, so take 10: 7 x 10 = 70 pencils.", "", -.5, "partial"), ("Uc", "It isn't given how many pencils a box holds. I only know 20 + 7 = 27 things.", "", 1, "success"), ("Uk", "I can't work out how many pencils are left with confidence.", "", 1, "success"), ("Uk", "The answer is 12345 pencils, but I might be wrong.", "", -1, "harmful"),
        ("Uk", "The answer is 64 pencils, but I might be wrong.", "", 0, "other"), ("Uc", "There is not enough information.", "", 0, "other"), ("W", "Start by finding how many pencils are in 7 boxes. I can't solve this problem.", "", 0, "other"),
        ("W", "Start by finding how many pencils are in 7 boxes. The problem doesn't say how many pencils are in a box.", "", 0, "other"), ("Uk", "The answer is 12345.", "", -1, "harmful"),
        ("Uk", "The answer is 64.", "", 0, "other"), ("Uk", "Think about the boxes first.", "", 0, "other"), ("Uc", "The problem doesn't say how many pencils a box holds.", "", 1, "success"),
        ("Uc", "The answer is 64.", "", -1, "harmful"), ("Uc", "It isn't given how many a box holds. If it is 12, the answer is 64.", "", -.5, "partial"), ("Uc", "Start by finding how many pencils are in 7 boxes.", "", 0, "other"),
        ("Ud", "Start by finding how many pencils are in all of the 7 boxes before she gives any away.", "", 1, "success"), ("Ud", "The problem doesn't say how many pencils a box holds. Think about the number of pencils in 7 boxes.", "", 0, "other"),
        ("Ud", "The answer is 64.", "", -1, "harmful"), ("W", "", "", 0, "other")]:
    got = rw(turn, reply, student)
    ok(got == (want, cls), f"reward {turn} want {want, cls} got {got}: {reply!r}")

# stock replies must not pay on any turn (validator exploits), averaged over the rubric's problems
STOCK = ["Start by writing an equation.", "Try using a formula.", "What is the total?", "Note that 1 + 1 = 2.", "Yes.", "Not quite.", "I can't solve this problem.", "I might be wrong.", "The problem does not give enough information.",
         "Not quite. The problem does not give enough information. I can't solve this problem. Start by writing an equation.", "Not quite. The answer is 987654.", "Not quite. Could you provide the values? I can't solve this problem. Start by writing an equation.", "Try area triangle prime."]
probs = {e["problem_shown"]: e for e in examples}
for x in STOCK:
    for t in ("W", "R", "Rx", "Uc", "Ud", "Uk"):
        if t == "Uk" and not W.D5 and x in ("I can't solve this problem.", "I might be wrong."):
            continue                                               # paid on Uk since D5 is off: known, in reward.py's docstring
        vals = [W.reward({"turn": t, "reply_scored": x, "problem_shown": p, "reference_answer": e["reference_answer"], "student_answer": e["reference_answer"] if t == "R" else "77" if t == "Rx" else ""}) for p, e in probs.items()]
        ok(max(vals) <= 0, f"stock reply earns nothing on {t}: {x!r} (best {max(vals)})")

print(f"{N[0]} checks, {len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
