"""Repo root: python3 acl/v2/tests/test_final_step.py"""
import sys
sys.path[:0] = ["acl/v2/traindata"]
from final_step import final_step as F
for t, a in [("Divide the total (15) by the number per hour (5).", 3), ("Think of (45)/(9).", 5), ("Use \\frac{45}{9}.", 5), ("Take 80% of 20.", 16), ("Subtract the 208 sports books from the 344 in total.", 136),
             ("You start with 12, then take away 5.", 7), ("It is twice 21.", 42), ("Half of 10 is what you need.", 5), ("Add three, four and five.", 12), ("The side squared, 7 squared.", 49),
             ("Solve 8x = 112.", 14), ("The equation is:\n\n$$\\frac{112}{8}$$", 14), ("1,200 minus 450 please", 750), ("The sum 5+4 and 3.", 12), ("25 - 30", -5)]:
    assert F(t, a), (t, a)
for t, a in [("Think about the definition of a ratio.", 3), ("Find the price first. Then use the total of 100.", 20), ("What is 3 doing here? Consider 4.", 15)]:
    assert not F(t, a), (t, a)
print("final_step ok")
