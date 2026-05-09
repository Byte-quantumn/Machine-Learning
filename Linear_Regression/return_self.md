📝 Short Note: return self in Python Classes:

return self returns the same object instance after modifying it inside a method.

What is self?
self refers to the current object calling the method.
It allows access to the object's attributes (self.w, self.b, etc.).

Why use return self?
1. Method Chaining
model = LinearRegression().fit(X, y)
Allows calling multiple methods in one line.

2. Professional API Design
Libraries like scikit-learn use this pattern.

3. No New Object Created
The method updates the existing object and returns it.
Memory reference stays the same.
    model = LinearRegression()
    print(id(model))

    trained_model = model.fit(X, y)
    print(id(trained_model))

    Both id() values will be the same.
    Meaning → same object in memory.

Without return self
The method returns None by default.
Chaining will fail.

Example 1 — Simple Class (No ML)
class Person:
    def __init__(self, name):
        self.name = name
        self.age = 0

    def set_age(self, age):
        self.age = age
        return self

    def greet(self):
        print(f"Hi, I'm {self.name}, age {self.age}")

p = Person("Kakarot")
p.set_age(21).greet()

What Happens?
p.set_age(21) updates self.age
return self returns the same object
.greet() runs on that same object

Output:
Hi, I'm Kakarot, age 21
This is called method chaining.

Now Remove return self
def set_age(self, age):
    self.age = age

Now try:
p.set_age(21).greet()

Error:
Because set_age() returns None by default.

So you're doing:
None.greet()
Which obviously fails.

What exactly is self?
When you do:
model = LinearRegression()

Python creates an object somewhere in memory.
Memory Address: 0xA123
Object: LinearRegression instance
And the variable model points to that memory.

So:
model  →  0xA123

Now What is self?
When you call:
model.fit(X, y)

Python internally does this:
LinearRegression.fit(model, X, y)

So inside fit:
self = model

They are the SAME thing.