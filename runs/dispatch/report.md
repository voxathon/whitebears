# Dispatch

32 of 120 training jobs scored. Hybrid and shuffle share one job when paired.

Positive paired gains favor the named arm. VM gains are differences in success probability and LM gains are reductions in bits per byte.

## VM

Hybrid won both comparisons on 2/5 matched seeds. Mean gains vs shuffle +0.00430 and receiver -0.00195. Minimum routing disagreement 32.68%. Stop scaling this variant on this task.

## LM

Hybrid won both comparisons on 2/5 matched seeds. Mean gains vs shuffle -0.00058 and receiver -0.01014. Minimum routing disagreement 0.28%. Stop scaling this variant on this task.

## Mean by arm

| Task | World | Arm | Seeds | Success or BPB |
|---|---|---|---:|---:|
| lm | validation | direct | 1 | 2.28600 |
| lm | validation | hybrid | 5 | 2.40067 |
| lm | validation | receiver | 5 | 2.39054 |
| lm | validation | shift | 1 | 2.36372 |
| lm | validation | shuffle | 5 | 2.40009 |
| vm | blind | damp | 1 | 0.82422 |
| vm | blind | delay | 1 | 0.81641 |
| vm | blind | direct | 1 | 0.81836 |
| vm | blind | dispatch | 1 | 0.81445 |
| vm | blind | dispatch_now | 1 | 0.81641 |
| vm | blind | hybrid | 5 | 0.81289 |
| vm | blind | random | 1 | 0.81250 |
| vm | blind | receiver | 5 | 0.81641 |
| vm | blind | shift | 1 | 0.81836 |
| vm | blind | shift_hold | 1 | 0.81250 |
| vm | blind | shuffle | 5 | 0.81016 |
| vm | blind | sync | 1 | 0.82031 |
| vm | blind | untied | 1 | 0.80859 |
| vm | mixed | damp | 1 | 0.85156 |
| vm | mixed | delay | 1 | 0.85352 |
| vm | mixed | direct | 1 | 0.86719 |
| vm | mixed | dispatch | 1 | 0.84375 |
| vm | mixed | dispatch_now | 1 | 0.86133 |
| vm | mixed | hybrid | 5 | 0.87148 |
| vm | mixed | random | 1 | 0.84961 |
| vm | mixed | receiver | 5 | 0.87344 |
| vm | mixed | shift | 1 | 0.85742 |
| vm | mixed | shift_hold | 1 | 0.86719 |
| vm | mixed | shuffle | 5 | 0.86719 |
| vm | mixed | sync | 1 | 0.88477 |
| vm | mixed | untied | 1 | 0.85742 |
| vm | parallel | damp | 1 | 0.88086 |
| vm | parallel | delay | 1 | 0.88867 |
| vm | parallel | direct | 1 | 0.88672 |
| vm | parallel | dispatch | 1 | 0.88086 |
| vm | parallel | dispatch_now | 1 | 0.89453 |
| vm | parallel | hybrid | 5 | 0.89648 |
| vm | parallel | random | 1 | 0.88672 |
| vm | parallel | receiver | 5 | 0.89414 |
| vm | parallel | shift | 1 | 0.88477 |
| vm | parallel | shift_hold | 1 | 0.89453 |
| vm | parallel | shuffle | 5 | 0.89687 |
| vm | parallel | sync | 1 | 0.90234 |
| vm | parallel | untied | 1 | 0.88086 |
| vm | predictable | damp | 1 | 0.92969 |
| vm | predictable | delay | 1 | 0.92578 |
| vm | predictable | direct | 1 | 0.91406 |
| vm | predictable | dispatch | 1 | 0.92969 |
| vm | predictable | dispatch_now | 1 | 0.91602 |
| vm | predictable | hybrid | 5 | 0.92539 |
| vm | predictable | random | 1 | 0.92578 |
| vm | predictable | receiver | 5 | 0.92500 |
| vm | predictable | shift | 1 | 0.92969 |
| vm | predictable | shift_hold | 1 | 0.94141 |
| vm | predictable | shuffle | 5 | 0.92305 |
| vm | predictable | sync | 1 | 0.92969 |
| vm | predictable | untied | 1 | 0.90430 |
| vm | serial | damp | 1 | 0.79492 |
| vm | serial | delay | 1 | 0.79492 |
| vm | serial | direct | 1 | 0.78711 |
| vm | serial | dispatch | 1 | 0.78320 |
| vm | serial | dispatch_now | 1 | 0.80078 |
| vm | serial | hybrid | 5 | 0.79141 |
| vm | serial | random | 1 | 0.77930 |
| vm | serial | receiver | 5 | 0.79570 |
| vm | serial | shift | 1 | 0.79102 |
| vm | serial | shift_hold | 1 | 0.79688 |
| vm | serial | shuffle | 5 | 0.78945 |
| vm | serial | sync | 1 | 0.79102 |
| vm | serial | untied | 1 | 0.78906 |

Partial means can cover different seeds. Use paired.csv for comparisons. See DISPATCH.md for cost accounting and exploratory controls.
