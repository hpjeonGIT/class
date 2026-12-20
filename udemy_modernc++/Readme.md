# Complete Modern C++ (C++11/14/17)
- Instructor: Umar Lone

## Section 1: Start here

## Section 2: Basic Language Facilities

### 23. Assignment
- Implement following functions using pointer arguments only
```cpp
#include <iostream>
int Add(int *a, int *b) {
  return *a+*b;
}
void AddVal(int *a, int *b, int *result) {
  *result = *a+*b;
}
void Swap(int *a, int *b) {
  int c;
  c = *a;
  *a = *b;
  *b = c; 
  // int *c; this is not working
  // c = a;
  // a = b;
  // b = c;
}
void Factorial(int *a, int *result) {
  if (*a > 1) {
    int *c = new int {*a - 1};
    Factorial(c,result);
    *result *= *a;
    delete(c);
  } else {
    *result = 1;
  }
}
int main() {
  int a {10}, b{22};
  std::cout << Add(&a, &b) << std::endl;
  int c {};
  AddVal(&a,&b,&c);
  std::cout << c << std::endl;
  Swap(&a,&b);
  std::cout << a << " " << b << std::endl;
  a = 4;
  Factorial(&a,&c);
  std::cout << c << std::endl;
  //  
  int *x = new int {10};
  int *y = new int {22};
  std::cout << Add(x,y) << std::endl;
  int *z = new int{};
  AddVal(x,y,z);
  std::cout << *z << std::endl;
  Swap(x,y);
  std::cout << *x << " " << *y << std::endl;
  *x = 4;
  Factorial(x,z);
  std::cout << *z << std::endl;
  delete(x);
  delete(y);
  delete(z);
  return 0;
}
```

### 33. For With Init (C++20 & C++23)
- `for(init-clause; range-declaration : range-expression) {...}`
- Sample code:
```cxx
#include<iostream>
int main() {
  // C++20 for init
  for (int index{}; auto x :{1,2,3}) {
    std::cout << index++ << ":" << x << std::endl;
  }
  // C++23 alias declaration
  for(typedef unsigned MYINT; MYINT x : {1,2,3} ) {
    MYINT tmp{};
    std::cout << tmp++ << ":" << x << std::endl;
  }
  return 0;
}
```
- Demo:
```bash
$ g++ ex33.cxx  -std=c++23
$ ./a.out 
0:1
1:2
2:3
0:1
0:2
0:3
```
- Why tmp++ is not updated? Because it is initialized for every loop

### 36. Inline functions
- Replacement of MACRO in C++11 (?)
- Injects inline function to the code, instead of calling the function
- Some functions will not be inlined
  - Large ones
  - Functions with too many conditional statements
  - Recursive functions
  - Functions invoked through pointers
- Modern compiler may inline non-inlined functions
- Macro vs inline
  - Macro
    - works through text substitution
    - error prone due to substitution nature
    - does not have an address
    - diffult to use with many lines
    - cannot be used for member functions of a class
  - Inline function
    - the call is replaced with the body
    - safe to use as it has function semantics
    - has an address
    - multiple lines can be used
    - class member functions can be used

### 37. Function pointers
- Pointer that holds the address of the function
- Can be used to indirectly invoke the function even if the function name is not known
- The type is same as the signature of the function (return type & arguments)
```cpp
// <ret> (*fnptr)(args) = &Function
int (*PtrAdd)(int,int) = &Add; // int Add(int,int)
int (*PtrAdd)(int,int) = Add; // & is optional
(*PtrAdd)(3,4); // valid expression
PtrAdd(3,4); // valid as well
```
- Sample code:
```cpp
#include <iostream>
void Prnt(int n, char c) {
    for (int i=0;i<n;i++) std::cout << c;
}
int main() {
    void (*fPnt)(int,char) = Prnt;
    (*fPnt)(3,'#');
    fPnt(5,'!');
    return 0;
}
```

### 38. Namespace
```cpp
#include<iostream>
namespace Avg {
    float calc(float x, float y) { return (x+y)/2.f;}
}
namespace Add {
    float calc(float x, float y) { return (x+y);}
}
int main(){
    float x=1.0f, y=2.3f;
    std::cout << Avg::calc(x,y) << std::endl;
    std::cout << Add::calc(x,y) << std::endl;
}
```

### 39. Nested Namespaces (C++17)
- In C++11:
```cxx
namespace A{
 namespace B{
  namespace C{
    void foo() { }
}}}
```
- From C++17:
```cxx
namespace A::B::C {
  void foo() {}
}
```

## Section 3: Memory Management - Part 1

## Section 4: classes and objects

### 49. Designated Initialization (C++20)
- For better readability
- The order must match the order of members when declared
```cxx
#include <iostream>
struct DB {
  int id;
  int age;
  char sex;
};
void ProcessDB(DB item) {std::cout << item.id <<":"<<item.age<<":"<<item.sex<<std::endl;}
int main() {
  //ProcessDB({123,21,'F'}); //C++11
  ProcessDB({.age=21, .id=123,.sex='F'}); //C++20
  return 0;
}
```

### 53. inline variables (C++17)
- Global name must be defined ONCE
  - Or use `extern` keyword in the header file and the header file can be included in many source files
  - `inline` (C++17) variable works similarly
- static member data can be initialized using `inline` inside of the class

### 55. Copy constructor - part I
- Creates copy of the object's state in another object
- Compiler may provide one automatically if there no copy constructor
    - This could be problematic if a class has pointer member data
- Default copy constructor will do shallow copy
    - Use `delete` to disable copy-constructor
    - If the code uses copy constructor, the compiler will produce error message, preventing the use of copy constructor
    - `default` means that copy constructor will use what the compiler provides
- Regarding initialization of objects using ()
```cxx
Myclass x;
...
Myclass z(x); <-- This will try to shallow copy
```
- Disabling constructor:
```
class Myclass {
    ...
    Myclass(const &Myclass) = delete;
    ...
}
```
- If pointer or deep-copy is necessary, provide copy-constructor manually
- If any function returns a class object, it is returned as a value (not reference). Then this will activate copy constructor of that class

### 56. Copy constructor - part II
- Operator `=` will do the shallow copy as well
    - This is an **assignment operator**
```
Myclass x;
...
Myclass z;
z = x; <--------  shallow copy will be done
```
- **Rule of 3**
    - All of followings must be defined if a user implements any of them
    - Destructor: `~Integer()`
    - Copy constructor: `Integer(const Integer & obj)`
    - Copy assignment operator: `Integer& operator= (A obj)`
- When a copy constructor is implemented, the argument must use address, not value, as it will recursively call another constructor
    - `Integer(const Integer & obj) {...}`

## Section 5: Copy & Move Semantics

### 59. L-value, R-value, & Rvalue references 
- L-value
  - Has a name
  - All variables are l-values
  - Can be assigned valueds
  - L-value persists beyond the expression
  - `x` in `x = 1` is l-value
  - `++x` returns l-value
  - Return by reference functions return l-value
- R-value
  - Does not have a name
  - R-value is a temporary value
  - Cannot be assigned values
  - R-value does not persist beyond the expression
  - `(x+y)` returns r-value
  - Return by value functions return r-value
- R-value references
  - Instroduced in C++11
  - A reference created to a temporary
    - This is why std::move() to use - convert L-value into a temporary
  - Represents a temporary
  - Use `&&` operator
  - cannot point to l-values
  - R-value references always bind to temporaries
  - L-value references always bind to l-values
```cxx
int &&r1 = 10; // R-value reference
int &&r2 = Add(5,8); // Add returns by value (temporary)
int &&r3 = 7+2; // expression returns a temporary value
```
- R-value reference may be used to detect temporary values
- `void Prnt(int x)` can handle Prnt(x) and Prnt(7)
- `void Prnt(int &x)` can handle Prnt(x) but NOT Prnt(7)
- `void Prnt(const int &x)` can handle Prnt(x) and Prnt(7)
- `void Prnt(int &&x)` or `void Prnt(const int &&x)` can handle Prnt(7) but NOT Prnt(x)
- When implementing functions, define multiple of them using overloading, to handle L-value/R-value argument
```cpp 
#include<iostream>
/*
void Prnt(int x) { // this is ambiguous and will not compile
    std::cout << "Prnt " << x << std::endl;
}
*/
void Prnt(const int& x ){ // handles l-value
    std::cout << "Prnt const int &x " << x << std::endl;
}
void Prnt(const int &&x) { // handles r-value
    std::cout << "Prnt const int&&x" << x << std::endl;
}
int main(){
    int x = 1;
    Prnt(x);
    Prnt(1);
}
```

### 60. String Class - I
- Explain why a following code doesn't run as expected:
```cxx
#include<iostream>
const char* TextInput() {
  char txt[12]{"hello world"};
  return txt;
}
int main() {
  auto name = TextInput();
  std::cout << name << std::endl;
  return 0;
}
```
- When TextInput() returns txt, it returns the address of txt which will expire stack memory when returns. See compiling message:
```bash
ex60.cxx: In function ‘const char* TextInput()’:
ex60.cxx:4:10: warning: address of local variable ‘txt’ returned [-Wreturn-local-addr]
    4 |   return txt;
```
- To fix, use heap memory
```cxx
#include<iostream>
const char* TextInput() {
  char *txt = new char[12]{"hello world"};
  return txt;
}
int main() {
  auto name = TextInput();
  std::cout << name << std::endl;
  delete []name;
  return 0;
}
```
- As it allocates memory from heap, it must deallocate after usage

### 61. String Class - II
- The rule of 3: if a class has ownership semantics, owning resources (memory allocation), it should almost certainly explicitly define all three of 1) destructor, 2) copy constructor 3) copy assignment operator
- This is for C++11. For modern C++ like C++17, check out Rule of 5 below

### 62. Copy Semantics & The Rule of 3
- Copy semantics
  - Copying creates a separate object with the same value
  - Resource-owning classes must copy the resource
  - Copying can be expensive
  - Copy constructor -> creates a new object
  - Copy assignment -> replaces an existing object's value
- Rule of 3
  - All should be defined if a user implements any one
    - Destructor
    - Copy constructor
    - Copy assignment operator
  - Applies to classes that owne a resource (ownership semantics)
    - Constructor requires the resource
    - Destructor frees the resource
    - Copy constructor performs a deep copy
    - Copy assignment also performs a deep copy
```cxx
#include <iostream>
class IntArray {
private:
    int* data; int size;
public:
    // Regular constructor
    IntArray(int s) : size(s), data(new int[s]) { std::cout << "regular constructor" <<std::endl;}
    // 1. Destructor: frees allocated memory
    ~IntArray() { delete[] data; std::cout << __func__ <<std::endl;}    
    // 2. Copy Constructor: allocates new memory and performs a deep copy
    IntArray(const IntArray& other) : size(other.size), data(new int[other.size]) {
        std::copy(other.data, other.data + size, data); std::cout << "copy constructor" <<std::endl;
    }
    // 3. Copy Assignment Operator: cleans up existing resource and deep copies
    IntArray& operator=(const IntArray& other) {
        if (this != &other) { // Guard against self-assignment
            delete[] data;
            size = other.size;
            data = new int[size];
            std::copy(other.data, other.data + size, data);
        }         std::cout << "copy assignment" <<std::endl;
        return *this;
    }
};
int main() {
  IntArray myarr(3);     // regular constructor
  IntArray exarr(myarr); // copy constructor
  IntArray parr = myarr; // copy constructor
  IntArray qarr(10);     // regular constructor
  qarr = exarr;          // copy assignment
  return 0; 
}
```

### 63. Copy Elision
- Optional optimization in a compiler
- May hide a temporary object created when assignment constructor works using raw data
- Since C++17, copy elision is mandatory
```cpp
#include<iostream>
#include<cstring>
class Str {
private:
  int len;
  char * txt;
public:
  Str(const char *input) {
    if (input != nullptr) {
      len = std::strlen(input);
      txt = new char [len + 1];
      std::strcpy(txt, input);
    }
   std::cout <<"constructor with const\n";}
   Str(const Str& other) : len(other.len),txt(new char[other.len]) {
   std::copy(other.txt,other.txt+len,txt); std::cout << "copy constructor\n"; }
   Str& operator=(const Str& other) {
     if (this != &other) { delete[] txt; len=other.len; txt = new char [len]; 
        std::copy(other.txt,other.txt+len,txt); std::cout << "copy assignment\n"; }
        return *this;}
  ~Str(){  std::cout << txt <<":"; 
  delete[] txt; std::cout << "destructor\n"; }
   const char * func() const {return txt;}
};
void Print(Str* obj) { // Address only. No constructor envolved.
   std::cout << obj->func() << std::endl;
}
void Print(Str obj) { // argument will cause copy constructor, being expensive
   std::cout << obj.func() << std::endl;
}
int main() {
  Str ob1("hello"); // constructor with const. Destructor later when program finishes
  Print(ob1);  // copy constructor -> hello -> destructor
  Print(&ob1); // hello only. No constructor/destructor
  Print("world"); // constructor with const -> world -> destructor
  return 0;
}
```
- If copy elision is disabled (g++ ex63.cxx -std=c++11 -fno-elide-constructors), `Print("world");` consumes constructor with const -> copy constructor -> world -> destructor -> destructor
  - A temporary object is copied from the instantiation of R-value
  - Default in g++ enables copy elision, and such a temporary object is optimized

### 64. Move Semantics - I
- Functions for L-Value/R-value
```cxx
#include<iostream>
void Print(const int &x) { std::cout << x << ":lvalue \n";}
void Print(const int &&x) { std::cout << x << ":rvalue \n";}
int main() {
  int x = 123;
  Print(x);   // 123:lvalue 
  Print(456); // 456:rvalue
  return 0;
}
```
- This gives an idea on how to make a constructor reading R-value

### 65. Move Semantics - II
- std::move() converts L-value into R-value object so R-value reference can accept it
- std::move() doesn't actually move any data in memory. It is just an unconditional typecast (static_cast<T&&>), making the argument as a temporary project so it can bind to an R-value reference

### 66. Move Elision
- Basically copy elision
```cxx
#include<iostream>
#include<cstring>
class Str {
private:
  int len = 0;
  char * txt = nullptr;
public:
  Str() { std::cout <<"constructor without input\n";}
  Str(const char *input) {
    if (input != nullptr) {
      len = std::strlen(input);
      txt = new char [len + 1]; // +1 for null terminator
      std::strcpy(txt, input);    }
      std::cout << txt << ":constructor with const\n";}
   Str(const Str& other) : len(other.len),txt(new char[other.len+1]) {
     std::copy(other.txt,other.txt+len+1,txt); 
     std::cout << "copy constructor\n"; }
   Str(Str&& other) noexcept {
     len = other.len; if (txt) {delete [] txt;} txt = other.txt;
     other.len = 0;
     other.txt = nullptr;
     std::cout << txt << ":move constructor\n"; }
   Str& operator=(const Str& other) {
     if (this != &other) { if (txt) {delete[] txt;} len=other.len; txt = new char [len+1]; 
        std::copy(other.txt,other.txt+len+1,txt); 
        std::cout << txt << ":copy assignment\n"; }
        return *this;}
   Str& operator=(Str&& other) noexcept {
     if (this != &other) { if (txt) { delete[] txt ;}  len=other.len; txt = other.txt; // note that txt is not new() but steals from other
        other.len = 0; other.txt = nullptr;
        if (txt) {std::cout << txt; } std::cout << ":move assignment\n"; }
        return *this;}
  ~Str(){  if (txt) std::cout << txt <<":"; if (txt) {delete[] txt;}  txt = nullptr;
           std::cout << "destructor\n"; }
   const char * func() const {return txt;}
};
void Print(Str* obj) { // Address only. No constructor envolved.
   std::cout << obj->func() << std::endl;
}
void Print(Str obj) { // argument will cause copy constructor, being expensive
   std::cout << obj.func() << std::endl;
}
Str dump(const char * txt) { return Str(txt);}
int main() {
  Str ob1("hello"); // constructor with const. Destructor later when program finishes
  Print(ob1);       // copy constructor -> hello -> destructor
  Print(&ob1);      // hello only. No constructor/destructor
  Print("world");   // constructor with const -> world -> destructor
  Str ob2(ob1);     // copy constructor (because ob1 is L-value)
  Str ob3;          // constructor without input
  ob3 = ob1;        // hello:copy assignment
  ob2 = dump("how");// how:constructor with const -> how: move assignment -> destructor
  Str ob4(std::move(ob1)); // hello:move constructor
  return 0;
}
```

### 67. Unconditional Move (std::move)
- Using the above sample code:
```cxx
  Str ob1("hello"); // constructor with const. Destructor later when program finishes
  Str ob2(ob1); // copy constructor
  Str ob3(static_cast<Str&&>(ob1)); // move constructor as R-value is made using static_cast -> ob1 will be null
```

### 68. Conditional Move (std::move_if_no_except)
- Move objects when it is safe
- Will not throw during move operation
- `noexcept` in C++ class
  - A promise that a function or class method will not throw an exception
  - Destructors are implicitly noexcept
  - When move constructor is marked as noexcept, std::vector will fast-move the elements
    - If not, slow/expensive copying
- Why we need noexcept in move operation in C++ class?
  - If an exception happens during move, std::vector may not be able to roll back changes
  - Without noexcept in move constructor, std::vector will try to copy every single element, which is very slow

### 69. Rule of 5 & 0
- Resource management
  - Some classes manage a resource
  - This resource may be a dynamically allocated memory, file handle, socket, etc
  - Such resources may be acquired in the constructor
  - Subsequently, you have to decide the action in case objects of such classes are copied, moved or destroyed
  - E.g. on destruction, the resource must be released to avoid leaks
- Rule of 5
  - If a class manages a resource, you must provide a user defined:
    - Destructor
    - Copy constructor
    - Copy assignment operator
    - Move constructor
    - Move assignment operator
- Rule of 0
  - When there is no ownership semantics
  - Do not define any of the special member functions
    - Its members can manage their own resources using RAII (Resource Acquisition Is Initialization) 
  - Compiler will generate special member functions for you
  - When user defined functions are implemented, such auto-generation will be avoided
```cxx
#include <iostream>
#include <string>
class Person {
  std::string m_Name {};
public:
  Person(const char *input) : m_Name(input) {}
};
int main() {
  Person p1{"Jane"};
  Person p2 = p1;
  return 0;
}
```
- Using `g++ -g -std=c++20 ex69.cxx ; objdump -S -l ./a.out`:
```asm
  Person p1{"Jane"};
    22a5:	48 8d 45 a0          	lea    -0x60(%rbp),%rax
    22a9:	48 8d 15 58 1d 00 00 	lea    0x1d58(%rip),%rdx        # 4008 <
_IO_stdin_used+0x8>
    22b0:	48 89 d6             	mov    %rdx,%rsi
    22b3:	48 89 c7             	mov    %rax,%rdi
    22b6:	e8 93 01 00 00       	call   244e <_ZN6PersonC1EPKc>
/home/hpjeon/hw/class/udemy_modernc++/69_ruleof5_0/ex69.cxx:10
  Person p2 = p1;
    22bb:	48 8d 55 a0          	lea    -0x60(%rbp),%rdx
    22bf:	48 8d 45 c0          	lea    -0x40(%rbp),%rax
    22c3:	48 89 d6             	mov    %rdx,%rsi
    22c6:	48 89 c7             	mov    %rax,%rdi
    22c9:	e8 fc 01 00 00       	call   24ca <_ZN6PersonC1ERKS_>
```
- If `Person p3 = std::move(p1);` is added, move operation is added
```
  Person p3 = std::move(p1);
    22ce:	48 8d 45 80          	lea    -0x80(%rbp),%rax
    22d2:	48 89 c7             	mov    %rax,%rdi
    22d5:	e8 43 07 00 00       	call   2a1d <_ZSt4moveIR6PersonEONSt16remove_referenceIT_E4typeEOS3_>
```
- Note that the sample class above uses std::string, achieving RAII from constructor

### 70. Rule of 0 & Special Member Functions
- If any of the five functions is implemented by users, then the move operations are not implicitly generated
```cxx
#include <iostream>
#include <string>
class Person {
  std::string m_Name {};
public:
  Person(const char *input) : m_Name(input) {}
  //~Person() = default;
  Person(Person&&) = default; // move operation defined but no copy operation
};
int main() {
  Person p1{"Jane"};
  Person p2 = p1; // compiler breaks here as no copy operation defined
  Person p3 = std::move(p1);
  return 0;
}
```
<img src="./part70.png" height="300">
- Ex: if move constructor is customized (implemented), copy constructor and copy assignment will be `=delete`, and move assignment will not be declared
  - If Copy operations are needed, then implement copy constructor/copy assignment manually

### 206. Mandatory Copy Elision - part I
- https://stackoverflow.com/questions/12953127/what-are-copy-elision-and-return-value-optimization
- Optimization technique to reduce the number of object creation

### 207. Mandatory Copy Elision - part II

### 74. [Deprecated] Move semantics
- For an object obj1, which points memory m1
  - Deep copy will make obj2, which points memory m2. m2 is copied from m1
    - Very slow
  - Shallow copy will make obj2, which points memory m1. When obj1 is deleted, obj2 points a wrong location
  - So move will make obj2, which points memory m1 while makes obj1 point null memory
    - This has to be done through class/member function definition


### 76. [Deprecated] Rule of 5 & 0
- Some class owns a resource
- Those resources may be acquired in the constructor
- When copy/move/destroy, users must decide what to do
  - When destroyed, the resource must be released
  - When copy/move, the resource must be handled as well
- Rule of 5
  - If a class has ownership semantics, you must provide a user-defined:
  - destructor
  - copy constructor: may need to allocate new memory
  - copy assignment operator: may need to allocate new memory
  - move constructor: may need to move the resource
  - move assignment operator: may need to move the resource
```Cpp
class Integer {
...    
Integer(); //default constructor
Integer(int value); // parameterized constructor
Integer(const Integer &obj); // copy constructor
Integer(Integer &&obj); // move constructor
Integer & operator=(const Integer &obj); // copy assignment
Integer & operator=(Integer && obj); // move assignment
```
- Sample code:
```cpp
#include <iostream>
class Integer{
private:
    int *x = nullptr;
    int len;
public:
    Integer() {	len = 0; x = nullptr; std::cout << x << ": default constructor\n";}
    ~Integer() { if (len > 0) {std::cout << x[0]; } std::cout << ":default destructor\n"; delete[] x;  len = 0; x = nullptr; }
    Integer(int value) { len = 1; x = new int[len]; x[0] = value; std::cout << x[0] << ": param constructor\n";}
    Integer(const Integer &other) : len(other.len) { x = new int [len]; std::copy(other.x,other.x+len,x); std::cout << x[0] << ": copy constructor \n";}
    Integer(Integer &&other) noexcept : len(other.len) {x = other.x; other.len = 0; other.x = nullptr; std::cout << x[0] << ":move constructor \n";}
    Integer &operator=(const Integer &other) noexcept {
         if (this != &other) { delete[] x; len=other.len; x = new int [len]; 
        std::copy(other.x,other.x+len,x); 
        std::cout << x[0] << ":copy assignment\n"; }
        return *this;}
    Integer &operator=(Integer && other) noexcept {
         if (this != &other) { delete[] x; len=other.len; x = other.x; other.len = 0; other.x = nullptr;
        std::cout << x[0] << ":move assignment\n"; }
        return *this;}
};
Integer Add(const int a, const int b) {
    return Integer(a+b); // this calls param constructor
}
int main() {
    Integer i1(123), i2(i1), i3;
    // i1(123) calls param constructor
    // i2(i1) calls copy constructor
    // i3 calls default constructor    
    i3 = i1; // this calls copy assignment
    Integer i4 {i1}; // this calls copy constructor
    i3 = Add(1,2); //Add() calls param constructor. Then Add() returns, it calls move assignment
    Integer i5(std::move(i3)); // default/move constructors are called
    return 0;
}
```
- If copy constructors are commented out, the compile will fail
  - Rule of 5
  - The above constructors are same as `Integer(const Integer &obj) = default;` as there is no pointer member data
- Rule of 0
  - If a class doesn't have ownership semantics, do not provide any of Rule of 5
  - Compiler will decide
    - User defined function may conflict
- Custom copy constructor will delete the default move constructor and operator
  - ? 
  - To use move constructor/operator, the custom move constructor/operator must be made
- parameterized constructor CANNOT use default/delete

### 77. [Deprecated] Copy elision
- `intClass a = 3` can be recognized as `intClass a = intClass(3)`
  - This will call move constructor
  - Intermediate constructor will not be used
  - **Return value optimization**

### 78. [Deprecated] std::move (C++11)
- std::move(x): a syntactic sugar of `static_cast<Myclass&&>(x)`

## Section 6: Operator Overloading

### 80. Operator overloading - part I
- Custom implementation for primitive operators
- Allows usage of user-defined objects in mathematical expressions
- Overloaded as functions but provides a convenient notation
- Implemented as member or global functions
- Usage: `<ret> operator <#> (<arguments>)`
  - `Integer &operator=(const Integer &obj) {}`
- Number of arguments
  - For global functions, same no. of arguments as the operands is required
  - For member functions,
    - Binary operator will require only one explicit argument
    - Unary operator will not require any argument
- Operator overloading is a **syntatic sugar** of functions
- postfix operator needs `int` argument type
  - Ref: https://docs.microsoft.com/en-us/cpp/cpp/increment-and-decrement-operator-overloading-cpp?view=msvc-170
  - `Integer &operator++();` : prefix increment like ++obj
  - `Integer operator++(int);` : postfix increment like obj++
    - postfix increment requires a temporary object and this is why prefix increment is more efficient
    - Ref: https://stackoverflow.com/questions/24901/is-there-a-performance-difference-between-i-and-i-in-c

### 81. Operator overloading - part II
- For `a=a`, address checking mechanism is necessary for `operator=`

### 82. Operator overloading - part III
- standard-out: `std::cout << a;`
```cpp
friend std::ostream & operator << (std::ostream &out, const Integer &a) {
    out << a.GetValue();
    return out;
}
```
- standard-in: `std::cin >> a;`
```cpp
friend std::istream & operator >> (std::istream &inp, Integer &a) {
    int x;
    inp >> x;
    a.SetValue(x);
    return inp
}
- Function call operator: `a();`
```cpp
void operator()() { ... }
```

### 83. Operator overloading - part IV
- Why "<<" or ">>" needs `friend` while `void()()` doesn't:
  - "*this" (object itself) is firt (left-hand) parameter
  - "std::cout" is located on the left side of "<<" or ">>"
  - Therefore, we define "<<" or ">>" as a free or non-member function

### 84. Operator overloading - part V
- Overloading `->` and `*`
- May add a class with destructor
  - Allows automatic memory deallocation when out-of scope
  - This is how **smart pointer** works

### 85. Operator overloading - part VI

### 86. Overloading operator []
```cxx
#include<iostream>
#include<string>
class Person {
   std::string m_Name {};
public:
  Person(const char *input) : m_Name(input) {}
  std::string GetValue() {return m_Name;}
  friend std::ostream & operator << (std::ostream &out, const Person &a){
    out << a.m_Name;
    return out;
  }
  void operator()() { std::cout << "function call operator() \n"; }
  char& operator[](size_t index) {   return m_Name[index];  }
  const char& operator[](size_t index) const { return m_Name[index]; }
}; 
int main() {
  Person p1{"Jane"};
  Person p2 = p1;
  std::cout << p2 << std::endl; // Jane
  p1();                         // function call operator() 
  p1[0] = 'x';
  std::cout << p1 << std::endl; // xane
  return 0;
}
```

### 87. Function Call Operator
```cxx
#include<iostream>
#include<string>
class Person {
   std::string m_Name {};
public:
  Person(const char *input) : m_Name(input) {}
  std::string GetValue() {return m_Name;}
  friend std::ostream & operator << (std::ostream &out, const Person &a){
    out << a.m_Name;
    return out;
  }
  std::string operator()(std::size_t i, std::size_t j) { return m_Name.substr(i,j-i+1);}
  const std::string operator()(std::size_t i, std::size_t j) const { return m_Name.substr(i,j-i+1);}
  char& operator[](size_t index) {   return m_Name[index];  }
  const char& operator[](size_t index) const { return m_Name[index]; }
}; 
int main() {
  Person p1{"Jane"};
  Person p2 = p1;
  std::cout << p2 << std::endl;      // Jane
  std::cout << p1(1,2) << std::endl; // an
  p1[0] = 'x';
  std::cout << p1 << std::endl;      // xane
  return 0;
}
```
- Why [] overloading uses char& while () overloading doesn't use &?
  - `p1[0] = 'x'` requires left-operand as `p1[0]` is used as L-value
- If the code doesn't have `p1[0] = 'x'`, [] operator can be declared as R-value:
```cxx
  char operator[](size_t index) {   return m_Name[index];  }
  const char operator[](size_t index) const { return m_Name[index]; }
```  

### 88. Multidimensional operator [] (C++23)
- Traditionally operator []  accepts only one argument
- C++23 introduces multidimensional operator [] and it can accept multiple arguments

### 89. Static operator() (C++23)
- In tradional operator(), *this pointer is passed while not used
- For stateless function objects (no member data is used) and lambdas, static operator() can remove *this pointer and save registers
  - Avoids overhead
  - Static member data can be used
```cxx
struct isEven{
    int data{2};
    static bool operator()(int x) { return x%2 == 0; }    
};
```

### 90. Static operator[] (C++23)

### 91. Operator overloading - part VII
- Rules
  - Associativity, precedence, & arity (operand count) does not change
  - Operator functions should be non-static
    - Except for new and delete
  - One arguement should be user defined type
  - Global overload if first operand is primitive type
  - Not all operators can be overloaded: . ? .* sizeof
  - Cannot define new operators
  - Overloaded for conventional behavior only

### 92. Type conversion - part I (basics)
- C-style casting is not recommended : `(float) a`
  - Type check is not done
- `static_cast<float> (a)`
- `reinterpret_cast` might be done b/w different types (int->char)
- `const_cast` ?

### 93. Type conversion - part II (primitive to user type)
- Compiler may convert initialization parameter implicitly
  - `MyInt obj2 = 456;`
  - To avoid such implicit conversion, use `explicit` keyword for the parameterized constructor
    - ` explicit MyInt(int input) : m_data(input) {}`
    - Now `MyInt obj2 = 456;` doens't work
- May implement assignment operator for `Integer i1 = 3`
```cxx
#include <iostream>
class MyInt{
 int m_data {};
public: 
 MyInt() {}
 explicit MyInt(int input) : m_data(input) {} // disables MyInt Obj2 = 456;
 MyInt &operator=(int input) noexcept{ m_data = input; return *this;} // Overrides assignment
 friend std::ostream & operator << (std::ostream &out, const MyInt &a) {
    out << a.m_data;
    return out;
}
};
int main(){
  MyInt obj1 {123};
  //MyInt obj2 = 456; // This is a creation, not assignment
  MyInt obj2;
  obj2 = 456; // This is an assignment
  std::cout << obj1 << std::endl;
  std::cout << obj2 << std::endl;
  return 0;
}
```

### 94. Type conversion - part III (User to primitive type)
- Type conversion operator
  - `operator <type> ()`
    - `operator int() { return x; }`
  - No argument/No return type
  - Now `int x = i6;` is allowed
- To avoid implicit conversion, may use `explicit` keyword
  - `explicit operator int() { return x; }`
  - Now `int x = static_cast<int>(i6);` is allowed
```cxx
#include <iostream>
class MyInt{
 int m_data {};
public: 
 MyInt() {}
 explicit MyInt(int input) : m_data(input) {}
 MyInt &operator=(int input) noexcept{ m_data = input; return *this;}   
 explicit operator int() {return m_data;} // int overloading. Note that 
 friend std::ostream & operator << (std::ostream &out, const MyInt &a) {
    out << a.m_data;
    return out;
}
};
int main(){
  MyInt obj1 {123};
  MyInt obj2;
  obj2 = 456; // This is an assignment
  int x = 4;
  //x = obj2; not working
  x = static_cast<int>(obj2); // now working
  std::cout << obj1 << std::endl;
  std::cout << obj2 << std::endl;
  std::cout << x << std::endl;
  return 0;
}
```

### 95. Type conversion - Part IV (User defined to user defined)
- Add operator overloading function or assignment overloading as shown above

### 96. Initialization vs. assignment & member initialization list
- Initialization list (calls parameterized constructor) is preferred than assignment as assignment has more function calls (default constructor + assignment operator)

## Section 7: Three-way Comparison Operator (Spaceship operator) (C++20)

### 97. Comparisons
- < > <= >= != ==
- Mixed type may need overloading
```cxx
#include <iostream>
class MyInt{
 int m_data {};
public: 
 MyInt() {}
 MyInt(int input) : m_data(input) { std::cout <<input << ":param constructor\n";}
 friend bool operator == (const MyInt &a, const MyInt &b) {
   return a.m_data == b.m_data;
 }
 friend std::ostream& operator<<(std::ostream& out, const MyInt& a) { return out << a.m_data; }
};
int main(){
  MyInt ob1{3}, ob2{6};
  std::cout << std::boolalpha;
  std::cout << (ob1 == ob2) << std::endl;
  std::cout << (ob2 == 6) << std::endl;
  std::cout << (6 == ob2) << std::endl;
  return 0;
}
```

### 98. Three-way Comparison (operator <=>)
- Since C++20
- Also called spaceship operator
- Can be manually defined or generatedy by the compiler using `=default`
- Performs a lexicographical comparison b/w the elements of the type
- Syntax: `auto operator <=> (const T &rhs) const = default;`
  - Requires <compare> header
```cxx
#include <iostream>
class MyInt{
 int m_data {};
public: 
 MyInt() {}
 MyInt(int input) : m_data(input) { std::cout <<input << ":param constructor\n";}
 auto operator <=> (const MyInt &) const = default;
};
int main(){
  MyInt ob1{3}, ob2{6};
  std::cout << std::boolalpha;
  std::cout << (ob1 == ob2) << std::endl;
  std::cout << (ob1 != ob2) << std::endl;
  std::cout << (ob1 < ob2) << std::endl;
  std::cout << (ob1 > ob2) << std::endl;  
  std::cout << (ob1 >= ob2) << std::endl;
  std::cout << (ob1 <= ob2) << std::endl;
  return 0;
}
```

### 99. Default Member-wise Comparison
- If member data are primitive or arrays of primitive then vakyes are compared
- If member data are pointers, then addresses will be compared

### 100. Rewritten Expressions
- Since C++20
- Compilers may rewrite comparison operators 
- `x@y` is transformed to `(x<=>y)@0` or to `0 @(y<=>x)`

### 101. Synthesized Expressions
- For member operators, the first argument must be the class type
- For non-class types, the operator must be overloaded separately for that type or as global operator
- `x@obj` is transformed to `0 @(obj<=>x)`
  - obj is the object of the class
  - x refers to any other type

### 102. Equality Operator
- operator== is auto-generated when operator<=> is =default
- If operator<=> is implemeneted manually, operator== is not auto-generated

### 103. Comparison Categories
- std::strong_ordering: equal values are indistinguishable, values can be ordered - e.g. int
- std::weak_ordering: equivalent values may be different, values can be ordered - e.g. case-sensitive strings
- std::partial_ordering: equal values may be distinguisable, values may have no ordering - e.g., floating point types
- Possible results are less, equal, greater, equivalent or unordered and can be compared with 0

### 104. User-Defined Operators

### 105. Using Legacy Operators with operator <=>
```cxx
#include <iostream>
#include <cstring>
class Person{
 char m_data[4];
public: 
 Person() {}
 Person(const char * input) {std::strcpy(m_data,input);}
 auto operator <=> (const Person &rhs) const {
 if (m_data == rhs.m_data) return std::strong_ordering::equal;
 if (m_data < rhs.m_data) return std::strong_ordering::less;
 return std::strong_ordering::greater;
 }
 auto operator==(const Person &rhs) const { return m_data == rhs.m_data; }
};
int main(){
  Person s1{"abc"}, s2{"abf"};
  std::cout << std::boolalpha;
  std::cout << (s1 == s2) << std::endl;
  std::cout << (s1 != s2) << std::endl;
  std::cout << (s1 < s2) << std::endl;
  std::cout << (s1 > s2) << std::endl;  
  std::cout << (s1 >= s2) << std::endl;
  std::cout << (s1 <= s2) << std::endl;
  return 0;
}
```

## Section 8: Memory Management - Part II

### 106. Raw pointers
- Q: factory function?
- Some good practice
```cpp
Integer *p = new Integer{value};
...
delete p; // deallocate memory
p = nulltpr; // clean the addres it is pointing
```
- Raw pointer work OK but smart pointer is recommended as it will prevent memory leak

### 107. std::unique_ptr
- Cannot be copied
- To send the unique pointer as an argument, use std::move
```cpp
void fnc1(std::unique_ptr<Integer> p) {...}
...
    fnc1(std::move(p));// after func1(p), p is deallocated
```
    - After fnc1(), p will be deallocated. To use again, reset()
- If the function argument is used as reference, the pointer still holds the memory after function
```cpp
void fnc2(std::unique_ptr<Integer> &p) {...}
...
    fnc2(p);// after func2(p), p is still allocated
    std::cout << p->GetValue() << std::endl;
```
- Unique pointer member function: release(), reset(), swap(), get(), ...
- Adding GetPointer() function as a member function
```cpp
class Integer{
...
    Integer *GetPointer() {return this;}
};
int main() {
    Integer *i1 = new Integer{123};
    std::shared_ptr<Integer> p{i1->GetPointer()};
    std::cout << p->GetValue() << std::endl;
    return 0;
}
```

### 108. Sharing Pointers
- When multipe pointers share a pointer from a different class
- Need to deallocate one by one in the end

### 109. Sharing std::unique_ptr

### 110. std::shared_ptr
- Increments as it is shared again
```cpp
class Employee{
    std::shared_ptr<Integer> m_pInteger{};
public:
    void SetInteger(std::shared_ptr<Integer> &i1) {
        m_pInteger = i1;
    }
    const std::shared_ptr<Integer>& GetInteger() const {
        return m_pInteger;
    }
};
int main() {
    std::shared_ptr<Integer> p{GetPointer(3)};
    p->SetValue(123); std::cout << p.use_count() << std::endl; //-> will be 1
    std::shared_ptr<Employee> e1 {new Employee{}};
    e1->SetInteger(p); std::cout << p.use_count() << std::endl; //-> will be 2
    std::shared_ptr<Employee> e2 {new Employee{}};
    e2->SetInteger(p); std::cout << p.use_count() << std::endl; //-> will be 3
    return 0;
}
```
- To remove shared ptr, use `p=nullptr;` or `p.reset()`

### 111. Weak ownership
- When using shared_ptr:
```cpp
class Employee{
    ...
    void SetInteger(std::shared_ptr<Integer> &i1) {
        m_pInteger = i1;
    }
    void PrintStatus() {
        std::cout << "At employee " <<m_pInteger.use_count() << std::endl;
    }
};
int main() {
    ...
    e1->SetInteger(p);
    ...
    e2->SetInteger(p);
    ...
    p = nullptr; std::cout << p.use_count() << std::endl; //-> prints 0
    e1->PrintStatus(); e2->PrintStatus(); // -> Still prints 2
    return 0;
}
```
  - Even though the memory of `p` at main is deallocated, the memory within Employee objects are not deallocated until the end

### 112. std::weak_ptr internals
- A weak pointer must be defined from a shared pointer
  - It referes the control object (count number) of the shared pointer
  - We check if the weak pointer is expired or not
  - When valid, use `.lock()` to retun the shared pointer
```cpp
class Employee{
    std::weak_ptr<Integer> m_pInteger{};
public:
    void SetInteger(std::weak_ptr<Integer> i1) {
        m_pInteger = i1;
    }
    const std::weak_ptr<Integer>& GetInteger() const {
        return m_pInteger;
    }
    void PrintStatus() {
        if (m_pInteger.expired()) {
            std::cout << " no longer available \n"; return;
        }
        std::cout << "At employee " <<m_pInteger.lock().use_count() << std::endl;
    }
};
int main() {
    std::shared_ptr<Integer> p{GetPointer(3)};
    p->SetValue(123); std::cout << p.use_count() << std::endl; // prints 1
    std::shared_ptr<Employee> e1 {new Employee{}};
    e1->SetInteger(p); std::cout << p.use_count() << std::endl; // prints 1
    e1->PrintStatus(); // prints 2
    std::shared_ptr<Employee> e2 {new Employee{}};
    e2->SetInteger(p); std::cout << p.use_count() << std::endl; // prints 1
    p->SetValue(456);
    e2->PrintStatus(); // prints 2
    p = nullptr; std::cout << p.use_count() << std::endl;
    e1->PrintStatus(); e2->PrintStatus(); // no longer available
    return 0;
}
```

### 113. Circular References
- If shared_ptr uses circular reference of classes, destructor may not work
  - Using weak poiners could be a solution
  - Not necessary to replace all shared_ptr into weak_ptr. Only one side may need weak_ptr

### 114. Deleter

### 115. Dynamic arrays
- std::unique_ptr can handle dynamic arrays but STL is recommended

### 116. Make functions
- `auto p = std::make_unique<Integer> (3);` is equivalent to `std::unique_ptr<Integer> p{GetPointer(3)};`
- `auto e1 = std::make_shared<Employee>();` is equivalent to `std::shared_ptr<Employee> e1 {new Employee{}};`

## Section 9: Useful C++ Facilities

### 117. Deprecated & Removed features in C++17
- Removed features
  - register keyword: a hint that specifies the variable should be stored in a register
  - Exception specifications: replaced by noexcept
  - operator++ on boolian variables
  - Trigraphs: 7-bit ASCII from old keyboards(?)
  - auto_ptr: replace with uniq_ptr
  - Library Functions: std::random_shuffle, std::unary_function, std::ptr_fun, std::bind1st, ...

### 118. Changines in C++17
- Direct list initialization with auto
  - For one element, auto deduces from that element
  - For multiple elements, it will be ill-formed
```cxx
auto a{1};     // int
auto b{1,2};   // ill-formed
auto c = {1};  // std::initializer_list
auto d = {1,2};// std::initializer_list
```  
- static_assert
  - Evaluated at compile time
  - When false, the compiler halt compilation
  - No runtime overhead
  - Constant expression only
  - For runtime, use `assert()` from <cassert>
  - Since C++17, no message is allowed
```cxx
int main() {
  static_assert(sizeof(void*) == 8, "Not 64bit architecture"
);
  static_assert(sizeof(int) == 4);
  return 0;
}
```
- Different begin & end types on range-based for loop
  - Begin iterator and end iterator might be different data type

### 119. Expressions Evaluation Order (C++17)
- Some C macro
  - Ref: https://docs.microsoft.com/en-us/cpp/preprocessor/predefined-macros?view=msvc-170
  - `__func__` : the name of the enclosing function
  - `__FUNCSIG__` : function signature for MSVC
  - `__PRETTY_FUNCTION__` : function signature for GCC
    - Ref: https://stackoverflow.com/questions/48857887/pretty-function-in-visual-c
  - `__DATE__` : compilation date of the current source file
  - `__FILE__` : the name of the current source file
  - `__LINE__` : the line number
  - `__STDC__` : 
```cpp
#include<iostream>
void Print() {
std::cout << "__func__:" << __func__ << std::endl
  << "__PRETTY_FUNCTION__: " << __PRETTY_FUNCTION__ << std::endl
  << "__DATE__:" << __DATE__  << std::endl
  << "__FILE__:" << __FILE__  << std::endl
  << "__LINE__:" << __LINE__  << std::endl
  << "__STDC__:" << __STDC__  << std::endl;
}
// << "__FUNCSIG__:" << __FUNCSIG__  << std::endl // for MSVC
int main() {
  Print();
  return 0;
}
```
- Screenshot
```bash
$ g++ -std=c++17 205_order/main.cc 
$ ./a.out 
__func__:Print
__PRETTY_FUNCTION__: void Print()
__DATE__:Apr 30 2022
__FILE__:205_order/main.cc
__LINE__:7
__STDC__:1
```
- Regarding: ``std::cout << a() << b() << c() ;`
  - a() or << is executed first?
  - Actually this example has same results for C++11 or C++17
  - Since C++17, one subexpression must finish completely (including its side effects) before another begins
```cxx
#include<iostream>
#include<string>
class Person {
   std::string m_Name {};
public:
  Person(const char *input) : m_Name(input) {}
  friend std::ostream & operator << (std::ostream &out, const Person &a){
    out << "<<:" << __PRETTY_FUNCTION__ <<  "\n"; 
    out << a.m_Name;
    return out;
  }
  Person operator()() { std::cout << "():" << __PRETTY_FUNCTION__ <<  "\n"; return *this;}
}; 
int main() {
  Person a{"Jane"}, b{"Cindi"}, c{"Mary"};
  std::cout << a() << b() << c() << std::endl;
  return 0;
}
```
- a() -> << -> b() -> << -> c() -> <<

### 120. Enums - Part I (Basics)
- Enumerator is converted into unsized integer but integer is not convereted into Enumerator
- Start from zero

### 121. Enums - Part II (Scoped Enums since C++11)
- `enum Color {RED, GREEN, BLUE};`: 0,1,2
- `enum Color {RED=4, GREEN, BLUE};`: 4,5,6
- `enum Color : char {RED='c', GREEN, BLUE};`: ASCII number of c,d,e
- Scoped Enums:
```cpp
enum class Color(RED, GREEN, BLUE);
...
Color c = Color::RED;
```
- But scoped Enums needs static_cast<int>() to std::cout

### 122. using Enum (C++20)
```cxx
#include<iostream>
enum class Color : int {RED=3, GREEN, BLUE};
int main() {
  Color c = Color::GREEN;
  {
   using enum Color;
   Color d = GREEN; // now we skip the namespace
   std::cout << (c == d) << std::endl;
  }
  return 0;
}
```

### 123. if & switch with initialization
- Enhanced if
  - `if (initialization ; condition) { ... }`
- Regular if:
```cpp
  std::string txt{"hello world"};
  std::ofstream out {"file.txt"};
  if (! txt.empty() ) {
    out << txt;
  } else {
    out << "no text";
  }
```
- Enhanced if:
```cpp
  if (std::ofstream out {"file.txt"}; ! txt.empty() ) {
    out << txt;
  } else {
    out << "no text";
  }
```
- Note that `out` is not visible outside of if-else statement
- We may need to check if `out` is nullptr or not 
```cpp
  if (std::ofstream out {"file.txt"}; out && !txt.empty() ) {
    out << txt;
  } else {
    //out << "no text"; if out is nullptr, this will crash
    std::cout << "something happend\n";
  }
```
- `switch` also can use similar initialization

### 126. String streams
- std::stringstream: read/write
- std::istringstream: read only
- std::ostringstream: write only

### 127. Raw string literals (C++11)
- `\` is a tap and `\n` is a new line
  - `"C:\TEMP\newfile.txt"` => `"C:\\TEMP\\newfile.txt"`
  - Or as a Raw String `R"(C:\TEMP\newfile.txt)"`
  - Use Raw string for path/directory or file names
- Using customized delimiter for complex string (C++17)
```cpp
#include<iostream>
#include<string>
int main() {
  std::cout << std::string("C:\temp\newfile.txt") << std::endl;
  std::cout << std::string("C:\\temp\\newfile.txt") << std::endl;
  std::cout << std::string(R"(C:\temp\newfile.txt)") << std::endl;
  std::cout << std::string(R"MSG(C:\temp\newfile.txt)MSG") << std::endl;  
  return 0;
}
```
```bash
$ g++ -std=c++17 118_rawstring/main.cc 
$ ./a.out 
C:	emp
ewfile.txt
C:\temp\newfile.txt
C:\temp\newfile.txt
C:\temp\newfile.txt
```

### 129. std::string_view - part I (C++17)
- Read-only 
- Can be accessed through .data()
- Will not work with C string functions as it might not have a null terminator
- Do not return string view to string from a function
- Do not assign temporary strings to string views
- Avoid as class members

### 130. std::string_view - part II (C++17)

### 131. Assignment 1
```cpp
#include <iostream>
#include <string>
#include <cstdio>
std::string ToUpper(const std::string &str) {
  std::string upper;
  for (const auto &el: str) {
    upper += toupper(el);
  }
  return upper;
}
std::string ToLower(const std::string &str) {
  std::string upper;
  for (const auto &el: str) {
    upper += tolower(el);
  }
  return upper;
}
int main(){
  std::string s0 = "Hello World";
  std::cout << ToUpper(s0) << ToLower(s0) << std::endl;
}
```

### 132. Assignment 2
```cpp
#include <iostream>
#include <string>
enum class Case{SENSITIVE, INSENSITIVE};
size_t Find( const std::string &src,
             const std::string &search,
             Case scase = Case::INSENSITIVE,
             size_t offset=0) {
  std::string l_src, l_search;
  std::cout << static_cast<int>(scase) << std::endl;
  if (scase == Case::INSENSITIVE) {
    for(auto &el: src) l_src += toupper(el);
    for(auto &el: search) l_search += toupper(el);
    return l_src.find(l_search, offset);
  } else {
    return src.find(search, offset);
  }
}
int main(){
  std::string s0 = "abc Hello World";
  std::cout << Find(s0, "hello") <<std::endl;
  std::cout << Find(s0, "bye") <<std::endl;
  std::cout << Find(s0, "hell0", Case::SENSITIVE) << std::endl;  
}
```
- Compare the return value with `std::string::npos` to see if the location is found or not

### 128. User-Defined literals
- A literal is a fixed value that appears directly in the code
  - 14u: unsized integer
  - 621l: long integer
  - 3.14f: float
  - 1'000'000: 1million since C++14
  - ref: https://en.cppreference.com/w/cpp/language/integer_literal
- User defined literals
  - `31.2_F` or `31.2_C` as Fahrenheit or Celsius
  - Needs underscore in the beginning
  - Literal operator functions cannot be member functions. Global functions only
```cpp
#include<iostream>
class Distance {
  long double m_km;
public:
  //Distance() = default;
  Distance(long double km) : m_km{km} {}
  //~Distance() = default;
  void print() {std::cout << m_km << "km" << std::endl;}
};
Distance operator"" _mi(long double v) {
  return Distance{v*1.6};
}
Distance operator"" _meter(long double v) {
  return Distance{v/1000.};
}
int main() {
  Distance d0{32.0_mi}; d0.print();
  Distance d1{1600.0_meter}; d1.print();
  return 0;
}
```
- `double` is not supported: https://stackoverflow.com/questions/16596864/c11-operator-with-double-parameter
  - `long double` works OK
  - `1600.0_meter` works but not `1600_meter`
    - Must be double
- Note `d0{32.0_mi}`, not `d0()`. This uses the initialization list
- Q: Is this really useful? What if a class requires multiple argument like `d0{10.0_mi, 3.1_km}`, can the  user-defined literal work?

### 133. Constant Expressions - constexpr
- Since C++11
- Represents an expression that is constant
- Can be evaluated at compile time
  - In other words, must be obvious to the compiler
- Constant exprssion function rules
  - Should accept and return literal type only: void, scalar of int, float, char, references, ...
  - Only one return is allowed at C++11
    - C++14 allows conditional multiple return
  - Implicitly inlined -> Use constexpr function in the header files only
```cpp
#include <iostream>
constexpr int GetNumber() { return 123; }
constexpr int Max(int x,int y) {
  if (x>y) {return x;}
  else {return y;}
  // return x>y ? x :y; // for C++11
}
int main() {
  constexpr int i = GetNumber(); std::cout << i << std::endl;
  constexpr int j = Max(i, 3);std::cout << j << std::endl;
  constexpr int k = Max(4, 3);std::cout << k << std::endl;
  return 0;
}
```

### 134. Literal Type - constexpr - II
```cxx
#include <iostream>
class Point {
  int m_x, m_y;
public:
  constexpr Point (int x, int y) : m_x{x},m_y{y} {}
  constexpr int GetX() const {return m_x;}
  constexpr int GetY() const {return m_y;}
};
int main() {
  constexpr Point a1(123,456);
  auto x = a1.GetX();          // evaluated at runtime
  constexpr auto y = a1.GetY();// evaluated at compiletime
  std::cout << x << " : " << y << std::endl;
  return 0;
}
```

### 136. if constexpr - part I (C++17)
- Compile-Time if
  - Allows the condition of an if statement to be evaluated at compile time
  - Also discards branches of an if statement at compile time
  - Evaluation condition must be a constant condition
  - if constexpr can be used inside functions, not outside
    - Cannot be used globally
    - Cannot replace preprocessing grammar
- Sample code
  - We may print a value from Print() function
  - In order to print the value when a pointer is loaded, we may print `*value` instead of `value`
  - For array, we may do for-loop, printing each element 
```cpp
#include <iostream>
#include <type_traits>
template<typename T>
void Print(const T& value) {
  if  (std::is_pointer_v<T>) {
    std::cout << *value << std::endl;
  } else if  (std::is_array_v<T>) {
    for (auto v: value) std::cout << v<< ' ';
    std::cout << std::endl;
  } else {
    std::cout << value << std::endl;
  }
}
int main() {
  int value {5};
  Print(value); // will break at *value and for loop
  Print(&value); // will break at for loop
  int arr[] = {4,3,2,1}; // this is OK for every condition
  Print(arr);
  return 0;
}
```
- This code will not be compiled as some data type (integer, pointer) is not valid in certain conditional statements
- Injecting `if constexpr`, the compiler will generate binary functions for each conditional statement, overloading different cases of argument types. Other branches are not compiled and invalid evaluation is avoided
```cpp
#include <iostream>
#include <type_traits>
template<typename T>
void Print(const T& value) {
  if constexpr (std::is_pointer_v<T>) {
    std::cout << *value << std::endl;
  } else if constexpr (std::is_array_v<T>) {
    for (auto v: value) std::cout << v<< ' ';
    std::cout << std::endl;
  } else {
    std::cout << value << std::endl;
  }
}
int main() {
  int value {5};
  Print(value);
  Print(&value);
  int arr[] = {4,3,2,1};
  Print(arr);
  return 0;
}
```

### 137. if constexpr - part II (C++17)
```cxx
#include<iostream>
int main() {
  if constexpr (sizeof(void*) == 8) { std::cout << "64bit\n";
  }
  else { std::cout << "32bit\n"; // in 64bit OS, this line is not converted into assembly at all as compiler knows that this line is not necessary
  }
  return 0;
}
```

### 138. C++20 constexpr Features
- More relaxed restrictions - usage of try/catch, dynamic_cast, typeid, etc
- Dynamic allocation using new/delete
- Compile time virtual functions
- More standard library facilities are now constexpr
  - Algorithms
  - Container operations 
  - Some containers (string, vector, array)

### 139. Immediate Function (consteval) (C++20)
- consteval
  - Introduces an immediate function - that must be evaluated at compile time
  - Supplied arguments must be usable for compile-time evaluation
  - Doesn't require invocation from a constant expression
  - Result does not have to be stored in a constexpr variable
  - Provides stronger guarantee than constexpr
  - Can invoke constexpr functions
  - Useful when a computation must be evaluated at compile time
```cxx
#include <iostream>
constexpr int GetN() { return 7; }
consteval int GetM() { return 9; }
int main() {
  constexpr auto i = GetN(); // evaluated at compile time
  auto j = GetN();           // might be evaluated at run time (?)
  constexpr auto k = GetM(); // evaluated at compile time
  auto l = GetM();           // evaluated at compile time
  std::cout << i << j << k << l << std::endl;
  return 0;
```

### 140. std::initializer_list(C++11)
- Enables a list input of {...} as function arguments
- Needs to use iterator to loop over the elements of the list

### 142. Assignment III
- Find an integer vector containing the positions of search word in the string
```cpp
#include <iostream>
#include <string>
#include <vector>
enum class Case{SENSITIVE, INSENSITIVE};
std::vector<int> FindAll(
  const std::string &src,
  const std::string &search,
  Case scase = Case::INSENSITIVE, size_t offset=0) {
  std::string l_src, l_search;
  std::vector<int> voffset;
  size_t loc = 0;
  if (scase == Case::INSENSITIVE) {
    for(auto &el: src) l_src += toupper(el);
    for(auto &el: search) l_search += toupper(el);    
  } else {
    l_src = src;
    l_search = search;    
  }
  while(true) {
    auto loc = l_src.find(l_search, offset);
    if (loc == std::string::npos) break;
    voffset.push_back(loc);
    offset = loc+l_search.size();
  }    
  return voffset;
}
int main() {
  auto x = FindAll("HelloHelloheLLo","hello");
  for (auto &el : x) std::cout << el << std::endl;
}
```

### 143. Union - I
- Gives the ability to represent all the members in the same memory
  - Not saving all of member data simultaneously. Only the newest is valid
- C++11 allows user-defined constructor for Unions
- Size of the storage is determined by the size of the largest member data
  - When a member data is updated, other member data will be over-ridden or contaminated

### 144. Union - II

### 145. I/O Formatting with Manipulators
- Manipulators
  - Objects or functions that control how data is displayed in an IO stream
  - Do not produce output by themselves
  - Control formatting, number/Boolean representation
  - Used by inserting directly into a stream using << or >>
  - Change the stream's state and remain in effect
  - Require <iomanip> header
```cxx
  std::cout << std::boolalpha << std::left << std::setw(20) strv << ' ' << std::fixed << std::setprecision(2) << floatv << ' ' << set::right << std::setw(20) << strvv << ' ' << boolv; 
```

### 146. Modern I/O Formatting (std::format)(C++20)
- Does not print to stream; only returns a formatted string
- Does not modify the state of the stream
```cxx
#include <format>
...
  auto mystr = std::format("{} {:<20} {:>8.2f} {:<15} {}", intv, strv, floatv, namev, boolv);
  std::cout << mystr << std::endl;
```  
- Since C++23:  
```  cxx
#include <print>
...
  std::print("{} {:<20} {:>8.2f} {:<15} {}", intv, strv, floatv, namev, boolv);
```

### 147. Attributes
- `[[deprecated("...")]]` :  text that could be used to explain the rationale for deprecation and/or to suggest a replacing entity 
  - Ref: https://en.cppreference.com/w/cpp/language/attributes/deprecated
- `[[nodiscard]]` :  text that could be used to explain the rationale for why the result should not be discarded 
  - Return value must be stored
  - Ref: https://en.cppreference.com/w/cpp/language/attributes/nodiscard

## Section 10: Object oriented programming

### 149. Inheritance & Composition
- Composition
  - Object composed in another object
  - Represents "has-a" relation
  - Reuse behavior
- Inheritance
  - Class inherits the feature of another class
  - Reuse & inherit behavior
  - Represents "is-a" relationship

### 150. Inheritance & Access modifiers
- Access modifier
  - private: only accessible from the class
  - public: accessible anywhere
  - protected: accessible only to child classes
- Inheritance modifiler
  - `class Child : <modifier> Base {};`
  - private: makes all access modifiers of Base as private
  - protected: public/protected of Base -> protected. Private remains as private
- Object construction
  - Constructors execute from base to child
  - Destructors execute from child to base

### 151. Project - I (Introduction)
- Banking application
  - Manage accounts
  - Customer operations : withdrawal, deposit
  - Admin tasks by the bank
  - Account class
    - Member data: name, accno, balance, ...
    - Member function: deposit, withdraw, transfer, ...
    - Savings/Checking child class

### 152. Project - II
- Child class CANNOT access private data of the base class
  - When child class implements a constructor, it MUST use the constructor of the base class
```cpp
class Account {
private:
  std::string m_Name;  float m_Balance;
public:
  Account(const std::string &name, float balance): m_Name(name), m_Balance(balance) {    }
...
};
class Savings: public Account {
  float m_Rate;
public:
  /* Savings(const std::string &name, float balance, float rate)
      : m_Name(name), m_Balance(balance), m_Rate(rate) {
      This will not work as it cannot acces m_Name, m_Balance, m_Rate which are private in the base class
  */
  Savings(const std::string &name, float balance, float rate)
  : Account(name, balance), m_Rate(rate) { }
```

### 154. Assignment
- Add Checking class
```cpp
#include <iostream>
class Account {
private:
  std::string m_Name;
  int m_AccNo;
  static int s_ANGenerator;
protected:
  float m_Balance;  
public:
  //Account();
  Account(const std::string &name, float balance): m_Name{name}, m_Balance{balance} {
    m_AccNo = ++s_ANGenerator;
    }
  ~Account()=default;
  const std::string GetName() const {return m_Name;}
  float GetBalance() const {return m_Balance; }
  int GetAccountNo() const {return m_AccNo; }
  void Deposit(float balance) { m_Balance += balance; }
  void Withdraw(float balance) { m_Balance -= balance; }
};
class Savings: public Account {
  float m_Rate;
public:
  /*
  Savings(const std::string &name, float balance, float rate)
  : m_Name(name), m_Balance(balance), m_Rate(rate) { m_AccNo = ++s_ANGenerator;  }; => This doesn't work */
  Savings(const std::string &name, float balance, float rate)
  : Account{name, balance}, m_Rate{rate} {} // MUST use the constructor of the base class
  ~Savings() = default;
};
class Checking: public Account {
  static float s_CheckingLimit;
public:
  Checking(const std::string &name, float balance): Account{name, balance} {}
  ~Checking() = default;
  void Withdraw(float balance) {
    if (m_Balance-balance < s_CheckingLimit) {
      std::cout << "Reached checking Limit. Withdrawal is disabled\n";
    } else {
      m_Balance -= balance; 
    }
  }
};
int Account::s_ANGenerator = 1000; // needs int in the beginning
float Checking::s_CheckingLimit = 50.00f; 
int main() {
  Account acc01("Bob",1000.00f);
  std::cout << "Initial balance " << acc01.GetBalance() << std::endl;
  acc01.Deposit(200.00f);
  acc01.Withdraw(380.00f);
  std::cout << "Current balance " << acc01.GetBalance() << std::endl;
  Savings acc02("Bob",1000.00f, 0.01f);
  std::cout << "Initial balance " << acc02.GetBalance() << std::endl;
  acc02.Deposit(200.00f);
  acc02.Withdraw(380.00f);
  std::cout << "Current balance " << acc02.GetBalance() << std::endl;
  Checking acc03("Bob",1000.00f);
  std::cout << "Initial balance " << acc03.GetBalance() << std::endl;
  acc03.Withdraw(700.00f);
  acc03.Withdraw(300.00f);
  std::cout << "Current balance " << acc03.GetBalance() << std::endl;
  return 0;
}
```

### 155. Project - III
- For Withdraw() function in Checking class, we can re-use the member function of the base class
```cpp
void Withdraw(float balance) {
    if (m_Balance-balance < s_CheckingLimit) {
      std::cout << "Reached checking Limit. Withdrawal is disabled\n";
    } else {
      Account::Withdraw(balance);
    }
  }
```
- Inheriting constructor since C++11
  - In the constructor of Checking class, `Checking(const std::string &name, float balance): Account{name, balance} {}` can be replaced with `using Account::Account;`, invoking the constructor of the base class
  - Savings account cannot use this method as it has one more argument
  - `objdump -d a.out -C > de-mangle.log` can confirm that `Checking::Account` actually calls `Account::Account`
```asm
    00000000000012ea <Checking::Account(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&, float)>:
...
    1318:	e8 35 fe ff ff       	callq  1152 <Account::Account(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&, float)>
```

### 156. Project - IV
- Virtual keyword: prevents the member function of the base class from working instead of the functions of the derived class
- Polymorphism: Let compiler know the base class only. Appropriate mapping to the derived class is done later.

### 157. Project - V
- Polymorphism
  - Different forms of the function are provided
  - The call is resolved at compile time or runtime
    - Ref: https://www.geeksforgeeks.org/polymorphism-in-c/
    - Runtime polymorphism or dynamic binding
      - Implemented through virtual mechanism
    - Compile time polymorphism or static binding
      - Achieved through function/operator overloading
        - Only through pointers or references
- Vtable & Vptr
  - Virtual table keeps the address of virtual functions
    - An array of pointers
  - Virtual pointer is generated by the compiler and points the virtual function in the virtual table

### 158. Project - VI
- When destructed, the destructor of Checking -> Account is executed accordingly
- But when `Account *acc04 = new Checking {"John", 10.}; delete acc04;`, the destructor of checking will not be invoked. This is why **the destructor of the base class MUST be `virtual`**

### 159. Project - VII
- `final` keyword: prevents a class from becoming a base class
  - `class Abc final {...};`
  - When tried to load, the compiler will yield an error message
- `override`: with `virtual` keyword in the base class, let derived class override the member function
  - If the member function of the base class doesn't have `virtual` keyword, compile error will appear
  - Example:
    - In the base class: `virtual float GetInterestRate() const {return m_Rate;}`
    - In the derived class: `float GetInterestRate() const override {return m_Rate;}`
      - `float GetInterstRate() override const {}` doesn't work. It breaks the signature (shape) of the fuction
- `override final`
  - Will disable the override by next derived classes
  - Ref: https://www.cppstories.com/2021/override-final/
  - In the base class `virtual void doSomething();`
  - In the first derived class `void doSomething() override final;`
  - In the next derived class `void doSomething() override;`=>This will yield compiler error

### 160. Project - VIII
- Upcasting: cast the derived class into the base class
  - `Checking ch; Account *p = &ch;`
  - Automatically done
- Downcast: cast the base class into a derived class
  - `Checking pch = static_cast<Checking*> (p)`
  - Needs manual casting
- Object slicing
  - A situation in which the compiler deliberately removes some part of an object
  - Occurs when child class object is assigned to a concrete base class object
  - ` Account a; Savings s; a = s`

### 161. Project - IX
- How to use the method of a derived class in the base class?
- Even though downcast may work, there is no gaurantee that it will point the correct function
- `typeid()`
  - For non-polymorphic object, it works at compile-time
  - For polymorphic, works at run-time
```cpp
int main() {
  Checking acc03("Bob",1000.00f);
  Account *p = &acc03;
  const std::type_info &ti = typeid(*p);
  if (ti == typeid(Savings)) {
    std::cout << " points to Savings object\n";
  } else {
    std::cout << " not Savings object\n";
  }
  std::cout << ti.name() << std::endl;
  return 0;
}
```

### 162. Project - X (dynamic_cast operator)
- Using `dynamic_cast` instead of `typeid()`
```cpp
int main() {
  Checking acc03("Bob",1000.00f);
  Account *p = &acc03;
  Savings *s = dynamic_cast<Savings*> (p);
  if (s) {
    std::cout << " points to Savings object\n";
  } else {
    std::cout << " not Savings object\n";
  }
  return 0;
}
```
- `dynamic_cast` works for reference too
  - `dynamic_cast<Savings&>(p)`
  - But nullptr is not returned when failed. Instead, it will throw an error. May use try/catch

### 163. Abstract class
- Pure virtual
  - Disables the member function to be activated
  - Makes the base class as abstract - cannot be instantiated
    - But a pointer or a reference still works
  - Use `pure specifier` as `= 0` for the base member function
- Abstract class
  - At least one pure virtual function
  - Can contain member data, non-virtual function, ...
  - Cannot be instantiated but used as a pointer or a reference
  - Establishes a contract with clients
    - Contract: checkable interfaces for SW components 
    - Ref: https://www.modernescpp.com/index.php/c-core-guidelines-a-detour-to-contracts
  - Used for creating interface
```cpp
#include <iostream>
class Document {
  public:
    virtual void Serialize() = 0;
};
class Text : public Document {
  public:
    void Serialize() override {std::cout << " from Text\n"; };
};
class XML : public Document {
  public:
    void Serialize() override {std::cout << " from XML\n"; };
};
int main() {
  XML xml;
  xml.Serialize();
  return 0;
}
```

### 164. Multiple inheritance
- Diamond inheritance
```
      A
    /   \
   B     C
    \   /
      D
```
- Constructor of D may invoke of the constructor A twice
  - In B and C, must use `virtual public A` instead of `public A`    

## Section 11: Diagonstics in Modern C++

### 165. assert Macro - I
- Programs can fail in different ways
  - Programmer errors
  - Runtime failures
  - Compile time problems
- Some problems are visible only at runtime
- Modern C++ provides different facilities to detect, report & investigate these problems
- assert Macro
  - A C macro that detects programming errors and voilated assumptions
  - Take a Boolean expression that is expected to be true
  - If false, the program is terminated
  - Defined in <cassert> header
  - Primarily used in debug/development builds
  - Disabled when NDEBUG is defined (usually in release buidls)
    - `g++ -DNDEBUG hello.cxx`
  - Should not be used for validating user input or valid runtime errors
- From /usr/include/assert.h:
```c
#  define assert(expr)							\
     (static_cast <bool> (expr)						\
      ? void (0)							\
      : __assert_fail (#expr, __ASSERT_FILE, __ASSERT_LINE,             \
                       __ASSERT_FUNCTION))
```
- Demo:
```bash
$ cat ex165.cxx
#include<iostream>
#include<cassert>
int main() {
  assert(sizeof(void*) == 7);
  return 0;
}
$ g++ -std=c++20 ./ex165.cxx 
$ ./a.out 
a.out: ./ex165.cxx:4: int main(): Assertion `sizeof(void*) == 7' failed.
Aborted (core dumped)
$ g++ -std=c++20 -DNDEBUG ./ex165.cxx 
$ ./a.out  
$ # no abortion
```

### 166. assert Macro - II

### 167. Compile-time Assertion (static_assert)
```cxx
#include<iostream>
//#include<cassert>
int main() {
  static_assert(sizeof(void*) == 7);
  return 0;
}
```
- Demo:
```bash
$ g++ -std=c++20 ex167.cxx 
ex167.cxx: In function ‘int main()’:
ex167.cxx:4:31: error: static assertion failed
    4 |   static_assert(sizeof(void*) == 7);
      |                 ~~~~~~~~~~~~~~^~~~
ex167.cxx:4:31: note: the comparison reduces to ‘(8 == 7)’
```
- -DNDEBUG option doesn't affect it
- static_cast() is heavily used with template to validate the data type
```cxx
#include<iostream>
template <typename T>
void Use(T a) {
  static_assert(std::is_arithmetic_v<T>, "Not an arithmetic type");
}
int main() {
  Use (7);
  Use (7.1);
  Use ("abc");
  return 0;
}
```
- Demo:
```bash
$ g++ -std=c++20 ex167.cxx 
ex167.cxx: In instantiation of ‘void Use(T) [with T = const char*]’:
ex167.cxx:9:7:   required from here
ex167.cxx:4:22: error: static assertion failed: Not an arithmetic type
    4 |   static_assert(std::is_arithmetic_v<T>, "Not an arithmetic type");
      |                 ~~~~~^~~~~~~~~~~~~~~~~~
ex167.cxx:4:22: note: ‘std::is_arithmetic_v<const char*>’ evaluates to false
```

assert | static_assert 
-------|--------------
C macro | C++11 declaration
Evaluated at runtime | Evaluated at compile-time
Depends on runtime values | Requires compile-time values
Terminates program when condition is false | Compilation fails when condition is false
Evaluates when program executes that assertion | Evaluates at compile-time before the program is built
Disabled when NDEBUG is defined | Cannot be disabled and is unaffected by NDEBUG
Defined in <assert> header | No header required


### 168. std::optional - part I (C++17)
- Why we need this: https://devblogs.microsoft.com/cppblog/stdoptional-how-when-and-why/
- When a function may or may not return a value
  - This doesn't mean that a function can skip "return" like a void function
  - When defined as std::optional<...>, it must have `return std::nullopt;`
- If it does not return a value, a common way is to compare with a predefined value such as 0, nullptr, true/false, etc
- std::optional<T> can represent a type that may or may not contain a value
  - Often called a nullable type
- Properties
  - No value is represented by std::nullopt
  - std::optional is a value type - can be copied through deep copy
  - Does not need to allocate any heap memory
  - Cannot store references inside std::optional
  - May throw std::bad_optional_access
  - Needs <optional> header
```cxx
#include<iostream>
#include<random>
#include<optional>
std::optional<int> func1() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(1,100);
  int rv = dist(gen);
  if (rv >50) return rv;
  return std::nullopt;
}
int main() {
  std::optional<int> v;
  for (int i=0; i<5; i++) {
    v = func1();
    if (v.has_value() ) {std::cout << i << ":" << v.value() << std::endl;
    } else { std::cout << i << ":no value\n";
    }
  }
  return 0;
}
```

### 169. std::optional - part II (C++17)
- .value(): returns the value. When value doesn't exist, unknown behavior
  - v.value() == *v
- .value_or(given_messg_or_value): when value is not available, the given argument works
```cxx
#include<iostream>
#include<random>
#include<optional>
std::optional<int> func1() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(1,100);
  int rv = dist(gen);
  if (rv >50) return rv;
  return std::nullopt;
}
int main() {
  std::optional<int> v;
  for (int i=0; i<5; i++) {
    v = func1();
    std::cout<< i << ":" << v.value_or(-999) << std::endl;
  }
  return 0;
}
```
- As func1() is defined as int type, a message in value_or() is not allowed. Only the same datatype only

### 170. std::optional - part III (C++17)
- When handling string or char, "" means an empty string or character, not null
- Therefore, in such case, `std::nullopt` must be used when `std::optional<std::string>` datatype is made. "" will try to create a string/character data anyway

### 171. std::expected - I (C++23)
- std::optional can handle cases when a return value has a value or std::nullopt
- std::expected
  - Since C++23
  - std::expected<T,E>
    - T: an expected value
    - E: error handling why the operation failed
  - Requires <expected> header
  - Ca avoid 0, -1, or nullptr to represent errors
- Value can be accessed using * or .value() method
- Error can be accessed through .error() method
  - Error types can be a simple std::string or a custom type

### 172. std::expected - II (C++23)
```cxx
#include<iostream>
#include<random>
#include<expected>
std::expected<int, const char *> func1() {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(1,100);
  int rv = dist(gen);
  if (rv >50) return rv;
  return std::unexpected("Invalid case found");
  //return std::expected<int, const char*>(std::unexpect, "Invalid case found"); // or equivalent form of the above line
}
int main() {
  std::expected<int, const char *> v;
  for (int i=0; i<5; i++) {
    v = func1();
    if (v) {
      std::cout<< i << ":" << *v << std::endl;
    } else {
      std::cout << i << ":" << v.error() << std::endl;
    }
  }
  return 0;
}
```
- Demo:
```bash
$ g++ -std=c++23 ex172.cxx 
$ ./a.out 
0:93
1:64
2:Invalid case found
3:67
4:Invalid case found
```

std::optional | std::expected 
--------------|---------------
C++17 | C++23
Represents a value or no value condition | Can represent a value or error condition
Does not contain failure information | Explicitly contains error information
Used when a value is absent & that information is sufficient | Used when an operation may fail for different reasons
Cannot indicate why the value is absent | Absence of a value can be represented with error information

### 173. Source Code information (std::source_location) (C++20)
- Using compiler specific macro:
```cxx
#include<iostream>
#ifdef LOGGING_ON
#if defined(_MSC_VER)
#define LOG std::cout << "[" << __FUNCSIG__ << " ]\n"
#elif defined(__GNUC__) || defined(__clang__)
#define LOG std::cout << "[" << __PRETTY_FUNCTION__ << " ]\n"
#else
#define LOG std::cout << "[" << __func__ << "]\n"
#endif
#else
#define LOG void(0)
#endif
int main() {
  LOG;
  return 0;
}
```
- Demo:
```cxx
$ g++ -DLOGGING_ON -std=c++20 ex173.cxx 
$ ./a.out 
[int main() ]
```
- This method relies on the compiler, not language grammar
- std::source_location
  - New class introduced in C++20
  - Provides information about the source code at runtime
    - file name
    - function name
    - line number
    - column number
  - The information is gathered at the point of instantiation
    - Instantiation and current() at the same time
  - Needs <source_location> header
- Instantiation
  - Default constructing std::source_location does not contain source code information
  - The information is captured through its current() member function
```cxx
#include<iostream>
#include<source_location>
#include<format>
#include<unistd.h>
inline void Log(const char * messages="", const std::source_location &loc = 
                std::source_location::current()) {
                std::cout << std::format("({})<{}>[{}]\n", loc.file_name(),
                 loc.line(),loc.function_name()); }
int main() {
  Log();
  sleep(1);
  Log();
  return 0;
}
```
- Demo:
```bash
$ g++ -std=c++20 ex173_20.cxx 
$ ./a.out 
(ex173_20.cxx)<10>[int main()]
(ex173_20.cxx)<12>[int main()]
```

### 174. Stack Tracing (std::stracktrace) - I (C++23)
- C++23 library facility that provides runtime information of the current sequence of function calls
- std::stacktrace and std::stacktrace_entry
- Needs <stacktrace> header
- Compiler dependent features - may need extra libs
```cxx
#include<iostream>
#include<stacktrace>
#include<string>
#include<vector>
#include<expected>
#include<format>
std::vector<std::string> user {"John", "Joe", "Bob"};
std::expected<std::string, std::string> return_user(int n) {
  try {
     return user.at(n);
  } catch (const std::exception &ex) {
    std::cout << std::format("===== STACK TRACE ====\n");
    std::cout << std::stacktrace::current() << "\n";
    return std::unexpected(ex.what());
  }  
}
int main() {
  int i;
  std::cin >> i;
  auto rv = return_user(i);
  if (rv)  std::cout << *rv << std::endl;
  return 0;
}
```
- Demo:
```bash
$ g++  -std=c++23 ex174.cxx  -lstdc++exp
$ ./a.out 
2
Bob
$ ./a.out 
3
===== STACK TRACE ====
   0# return_user[abi:cxx11](int) at :0
   1# main at :0
   2# __libc_start_call_main at ../sysdeps/nptl/libc_start_call_main.h:58
   3# __libc_start_main_impl at ../csu/libc-start.c:360
   4# _start at :0
   5# 
```
- Available information depends on debug option, optimization level, and the scope of variables

### 175. Stack Tracing (std::stracktrace) - II (C++23)
```cxx
#include<iostream>
#include<stacktrace>
#include<string>
#include<vector>
#include<expected>
#include<format>
std::vector<std::string> user {"John", "Joe", "Bob"};

std::expected<std::string, std::string> return_user(int n) {
  try {
     return user.at(n);
  } catch (const std::exception &ex) {
    std::cout << std::format("===== STACK TRACE ====\n");
    //std::cout << std::stacktrace::current() << "\n";
    for (const std::stacktrace_entry &ste : std::stacktrace::current()) {
      std::cout << std::format("<{}> {} [{}]\n",ste.source_line(),
      ste.source_file(), ste.description());
    }
    return std::unexpected(ex.what());
  }  
}
int main() {
  int i;
  std::cin >> i;
  auto rv = return_user(i);
  if (rv)  std::cout << *rv << std::endl;
  return 0;
}
```
- Demo:
```bash
$ g++  -std=c++23 ex175.cxx -g -O0  -lstdc++exp
hpjeon@hakuneMini:~/hw/class/udemy_modernc++/174_stacktrace$ ./a.out 
3
===== STACK TRACE ====
<15> /home/hpjeon/hw/class/udemy_modernc++/174_stacktrace/ex175.cxx [return_user[abi:cxx11](int)]
<25> /home/hpjeon/hw/class/udemy_modernc++/174_stacktrace/ex175.cxx [main]
<58> ../sysdeps/nptl/libc_start_call_main.h [__libc_start_call_main]
<360> ../csu/libc-start.c [__libc_start_main_impl]
<0>  [_start]
<0>  []
```

### 176. Exception Handling - part I (Basics)
- Mechanism to handle errors in programs that occur at runtime
- These errors are called exceptions
- Exist outside of the normal functioning of the program
- Requires immediate handling by the program
- If not handled, the program crashes
- Cannot be ignored, unlike C error handling (retunr 0 or -1)
- Mechanism
  - try
    - Testing code
  - throw
    - Exception from the try block
    - Exception is an object that is constructed in throw statement
  - catch
    - Handler that cathes the exception block
    - Multiple cat blocks can exist
```cpp
#include <iostream>
#include <vector>
int Process(int16_t count) {
  int16_t* x = (int16_t*)malloc(count*sizeof(int16_t));
  if (x==nullptr) {
    throw std::runtime_error("cannot allocate");
  }
  free(x);
  return 0;    
}
int main() {
  try {
    int rv = Process(std::numeric_limits<int16_t>::max()+1);
  } catch (std::runtime_error &ex) {
    std::cout << "we have: " << ex.what() << std::endl;
  }
  return 0;
}
```

### 177. Exception Handling - part II (Multiple Catch Blocks)
```cpp
#include <iostream>
#include <vector>
int Process(int16_t count) {
  if (count < 10 & count > 0) 
    throw std::out_of_range("Count should be >10");
  if (count == 100)
    throw std::runtime_error("Designed to throw at 100");
  int16_t* x = new int16_t[count];
  delete[] x;
  return 0;    
}
int main() {
  try {
    int rv = Process(33000);
  } catch (std::runtime_error &ex) {
    std::cout << "error_message is : " << ex.what() << std::endl;
  }
  catch (std::out_of_range &ex) {
    std::cout << "error_message is : " << ex.what() << std::endl;
  }
  catch (std::bad_alloc &ex) {
    std::cout << "error_message is : " << ex.what() << std::endl;
  }
  catch (std::exception &ex) {
    std::cout << "error_message IS : " << ex.what() << std::endl;
  }
  catch (...) {
    std::cout << "no identity of exception " << std::endl;
  }
  return 0;
5}
```
- All of exception is inherited from std::exception and  `catch (std::exception &ex) {    std::cout << "error_message IS : " << ex.what() << std::endl;  }` might be located in the end of catch block
- `catch (...) {    std::cout << "no identity of exception " << std::endl;  }` can catch anything but it doesn't tell any details of the exception caught. Not recommeded to use

### 178. Exception Handling - Part III (Stack unwinding)
- Stack unwinding
  - When exception is caught, local object which was created on stack will be destructed using the destructor
  - If an object is created on heap, memory deallocation is not done and memory leak will happen
    - **Use smart pointer instead of a raw pointer**
    - Or use std::vector
```cpp
#include <iostream>
#include <memory>
class myObj {
public:
  myObj()  {std::cout << "created\n";}
  ~myObj() {std::cout << "removed\n";}
};
int Process(int16_t count) {
  myObj t1;
  myObj *t2 = new myObj;
  std::unique_ptr<myObj> t3 {new myObj};
  if (count <10 )
    throw std::out_of_range("too small");
  delete t2;
  return 0;    
}
int main() {
  try {
    int rv = Process(3);
  }
  catch (std::exception &ex) {
    std::cout << "error_message IS : " << ex.what() << std::endl;
  }
  return 0;
}
```

### 179. Exception Handling - Part IV (Nested exceptions)
- Nested exception
  - std::vector<bool> does not obey the standard container rules : https://stackoverflow.com/questions/34079390/range-for-loops-and-stdvectorbool
```cpp
#include <iostream>
#include <vector>
int Process(int16_t count) {
  std::vector<bool> b1 {true, false, true, false, true, false};
  int ierr {};
  for (auto el : b1) {
    try {
      if (!el) {
        ++ierr;
        throw std::runtime_error("false found");
      }
    } catch (std::runtime_error &ex) {
      std::cout << "Error found: " << ex.what() << std::endl;
      if (ierr>2) {
        throw std::out_of_range("throwing to the first layer");
      }
    }
  }
  return 0;    
}
int main() {
  try {
    int rv = Process(3);
  }
  catch (std::exception &ex) {
    std::cout << "first layer error_message IS : " << ex.what() << std::endl;
  }
  return 0;
}
```

### 180. Exception handling - Part V (Constructor & Destructor)
- If an error is to be thrown from a constructor, raw pointers must be avoided as member data
  - The destructur will not be invoked
- Use STL or smart pointers

### 181. Exception handling - Part VI (noexcept keyword in C++11)
- noexcept
  - Applied to functions
  - Indicates the function does not throw exceptions
  - Compiler can do optimization on such functions
  - An exception from such functions will terminate the program
```cpp
int Sum(int x, int y) noexcept(true) {...}
```

### 182. noexcept update (C++17)
- noexcept function pointer must point to another noexcept
- Regular function pointer can point a regular or noexcept
```cpp
void foo() noexcept{}
void bar() {}
int main() {
  // void (*p)();
  // p = foo;// works
  // void (*p)() noexcept;
  // p = foo; // works
  // void (*p)() noexcept;
  // p = bar; // not compiled
  void (*p)() noexcept;
  p = foo; // works
  return 0;
}
```

### 183. Introduction to ASan (Address Sanitizer)
- Use `-fsanitize=address`
- Demo:
```bash
$ cat ex183.cxx
#include <iostream>
int main() {
  int *x = new int[] {1,2,3,4};
  for (int i=0; i<= 4; i++) std::cout << x[i] << std::endl;
  return 0;
}
$ g++ -fsanitize=address -std=c++20 ./ex183.cxx 
hpjeon@hakuneMini:~/hw/class/udemy_modernc++/183_addressSan$ ./a.out 
1
2
3
4
=================================================================
==16666==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x502000000020 at pc 0x5f3cf69be3c2 bp 0x7ffca25de180 sp 0x7ffca25de170
READ of size 4 at 0x502000000020 thread T0
...
SUMMARY: AddressSanitizer: heap-buffer-overflow (/home/hpjeon/hw/class/udemy_modernc++/183_addressSan/a.out+0x13c1) (BuildId: b532ccc00d55bd93ee35b680563ba76c0eb3bd64) in main
Shadow bytes around the buggy address:
  0x501ffffffd80: 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  0x501ffffffe00: 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  0x501ffffffe80: 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  0x501fffffff00: 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
  0x501fffffff80: 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
=>0x502000000000: fa fa 00 00[fa]fa fa fa fa fa fa fa fa fa fa fa
  0x502000000080: fa fa fa fa fa fa fa fa fa fa fa fa fa fa fa fa
```
- Enabling `-fsanize=address` will be 2x slow. So use at Debug build only

## Section 12: File Input & Output

### 184. Introduction to Filesystem library (DEPRECATED)
- `experimental/filesystem` in c++17 (?)
    - Not sure this works at c++11/14 only or at c++17
```cpp
#include <iostream>
#include <experimental/filesystem>
int main() {
  using namespace std::experimental::filesystem;
  path p{ R"(/etc)"};
  if (p.has_filename()) std::cout << p.filename() << std::endl;
  //
  directory_iterator beg {p};
  directory_iterator end{};
  while (beg !=end) {
    std::cout << *beg << std::endl;
    ++beg;
  }
  return 0;
}
```
- Needs `-lstdc++fs` 
```bash
$ g++ -std=c++17 119_fs/main.cc  -lstdc++fs
$ ./a.out 
"etc"
"/etc/anacrontab"
"/etc/pcmcia"
...
```

### 185. Filesystem - path
```cpp
#include <iostream>
#include <filesystem>
namespace fs = std::filesystem ;
void UsingPath() {
	fs::path selectedPath{R"(E:\Data\Material\C++\Assignments.docx)"} ;
	std::cout << selectedPath << std::endl;
	std::cout << selectedPath.string() << std::endl;
	selectedPath.remove_filename() ;
	selectedPath /= "newfile" ;
	if (selectedPath.has_root_name()) {
		std::cout << "root name\t = " << selectedPath.root_name().string() << std::endl;
	}
	if (selectedPath.has_root_path()) {
		std::cout << "root path\t = " << selectedPath.root_path().string() << std::endl;
	}
	if (selectedPath.has_root_directory()) {
		std::cout << "root directory\t = " << selectedPath.root_directory().string() << std::endl;
	}
	if (selectedPath.has_parent_path()) {
		std::cout << "parent path\t = " << selectedPath.parent_path().string() << std::endl;
	}
	if (selectedPath.has_relative_path()) {
		std::cout << "relative path\t = " << selectedPath.relative_path().string() << std::endl;
	}
	if (selectedPath.has_filename()) {
		std::cout << "filename\t = " << selectedPath.filename().string() << std::endl;
	}
	if (selectedPath.has_stem()) {
		std::cout << "stem part \t = " << selectedPath.stem().string() << std::endl;
	}
	if (selectedPath.has_extension()) {
		std::cout << "extension\t = " << selectedPath.extension().string() << std::endl;
	}
}
```

### 186. Filesystem - directory_entry
```cpp
void TraversingDirectory(std::string_view file) {
	fs::path currentPath{file} ;
	std::vector<fs::directory_entry> dir_entries{} ;
	for(const auto & dir_entry : fs::directory_iterator{currentPath}) {
		dir_entries.push_back(dir_entry) ;
	}
	std::partition(dir_entries.begin(), dir_entries.end(), [](const fs::directory_entry & de) {
		return de.is_directory() ;
	}) ;
	for(const auto &dir_entry : dir_entries) {
		switch(const auto &p = dir_entry.path() ;/*dir_entry.status().type()*/ fs::status(p).type()) {
		case fs::file_type::directory:
			std::cout << "[DIR]\t" << p.string() << std::endl; 
			break ;
		case fs::file_type::regular:
			std::cout << '\t' << p.string() << '\t' << dir_entry.file_size() << std::endl; 
			break ;
		}
	}
}
```

### 187. Filesystem - directory functions
- `create_directory()` returns true/false by the status 

### 188. Filesystem - Permissions
```cpp
void demo_perms(fs::perms p)
{
    std::cout << ((p & fs::perms::owner_read) != fs::perms::none ? "r" : "-")
              << ((p & fs::perms::owner_write) != fs::perms::none ? "w" : "-")
              << ((p & fs::perms::owner_exec) != fs::perms::none ? "x" : "-")
              << ((p & fs::perms::group_read) != fs::perms::none ? "r" : "-")
              << ((p & fs::perms::group_write) != fs::perms::none ? "w" : "-")
              << ((p & fs::perms::group_exec) != fs::perms::none ? "x" : "-")
              << ((p & fs::perms::others_read) != fs::perms::none ? "r" : "-")
              << ((p & fs::perms::others_write) != fs::perms::none ? "w" : "-")
              << ((p & fs::perms::others_exec) != fs::perms::none ? "x" : "-")
              << '\n';
}
void Permissions(std::string_view file) {
	fs::path file_to_modify{file} ;
	if(!fs::exists(file_to_modify)) {
		std::cout << "Path does not exist = >" << file_to_modify.string() << std::endl ;
		return ;
	}
	auto perm = fs::status(file_to_modify).permissions() ;
	demo_perms(perm) ;
	std::cout << "Changing permissions\n" ;
	fs::permissions(file_to_modify,fs::perms::owner_write, fs::perm_options::add) ;
	perm = fs::status(file_to_modify).permissions() ;
	demo_perms(perm) ;
```

### 189. File IO - part I (Basics)
- File open modes
    - app: appending
    - binary: open as binary
    - in: for reading
    - out: for writing
    - trunc: Overwriting
    - ate: seek to end after open
    - can be combiled such as `std::ios:in | std::ios::out`

### 190. File IO - part II (Error Handling)
- Stream state flags
    - good(): no error
    - bad(): irrecoverable stream error
    - fail(): IO Operation failed
    - eof(): end of file reached during input
- When no more characters can be read from a file, eofbit and  failbit are set while goodbit is set as false
```cpp
#include<iostream>
#include<fstream>
#include<string>
void Write() {
  std::ofstream out{"data.txt"};
  out << "hello world\n";
  out << 123 << std::endl;
  out.close();
}
void Read() {
  std::ifstream inp { "data.txt"};
  if(!inp.is_open()) {
    std::cout << "Cannot open the file\n";
    return;
  }
  std::string msg;
  std::getline(inp,msg);
  int value {};
  inp >> value;inp >> value; // 2nd value is not valid
  if (inp.fail()) {std::cout << "cannot read\n";}
  if (inp.eof()) {std::cout << "EOF reached\n";}
  if (inp.good()) {
    std::cout << "IO successful\n";
  } else {
    std::cout << "IO failed\n";
  }
  inp.close();
  std::cout << msg << ":" << value << std::endl;
}
int main() {
  Write();
  Read();
  return 0;
}
```
- `inp.clear()` will clear the fail status
- `inp.setstate(std::ios::failbit)` may set new fail status

### 191. File IO - part III (Copy Utility)
- Reading entire lines of a file
```cpp
std::ifstream inp {"input.data"};
std::string line;
while (!std::getline(input.line).eof()) {
    std::cout << line << std::endl;
}
```

### 192. File IO - part IV (Charactor IO & Seeking)
- Writing character
    - `out.tellp()` shows the current position
```cpp
std::ofstream out {"output.txt"};
std::string msg {"hello world"};
for (char ch : msg) out.put(ch);
```
- Reading character
    - `inp.tellg()` shows the current position
    - `inp.seekg(offset,mode)` sets the current position
        - mode would be one of std::ios::beg, std::ios::curr, std::ios::end
```cpp
std::ifstream inp {"input.data"};
char ch {};
while (inp.get(ch)) {
    std::cout << ch;
}
```

### 193. File IO - part V (Binary IO)
- No EOF character in binary files

### 194. Assignment I 
- Copying binary files
```cpp
#include <iostream>
#include <fstream>
#include <string>
#include <experimental/filesystem>
int main() {
  using namespace std::experimental::filesystem;
  path source(current_path());
  source /= "abc.jpg";
  path dest(current_path());
  dest /= "Copy.jpg";
  std::ifstream input { source, std::ios::binary|std::ios::in };
  if (!input) {
    std::cout << " source file missing\n";
    return -1;
  }
  if (exists(dest)) {
    std::cout << "file : " << dest << " will be over-written\n";
  }
  std::ofstream output { dest, std::ios::binary|std::ios::out };
  output << input.rdbuf();
  return 0;
}
```
- Ref: https://stackoverflow.com/questions/5420317/reading-and-writing-binary-file

### 195. Assignment II
- Copy the entire contents of the folder

## Section 13: Templates
- For generic programming

### 198. Introduction to Templates
- Templates
  - Generalizes SW components
  - High performance algorithms & classes
  - Compile time; no runtime costs are involved  
- If the templated function is not called, compiler will not instantiate the functions at all
  - if int/float types are called, only functions of int/float are produced/compiled
```cpp
#include <iostream>
template<typename T>
T find_max(T a, T b) {
  return a>b ? a: b;
}
int main() {
  std::cout << find_max(1,3) << std::endl;
  std::cout << find_max(1.f,3.f) << std::endl;
  return 0;
}
```
- Used find_max() with integer or float only
```assembly
00000000000009ab <int find_max<int>(int, int)>:
...
00000000000009c7 <float find_max<float>(float, float)>:
```
- Binary finds only int and float version only
  - If double data type is called, then compiler will instantiate double version in the assembly

### 199. Assignment I
- Convert following functions into templates
  - int Add(int x, int y)
  - int ArraySum(const in *pArr, size_t arrSize);
  - int Max(const int *pArr, size_t arrSize);
  - std::pair<int,int>MinMax(const int *pArr, size_t arrSize);
```cpp
#include <iostream>
template<typename T>
T Add(T a, T b) {
  return a+b;
}
template<typename T>
T ArraySum(const T *pArr, size_t arrSize) {
  T local_sum {};
  for(size_t i=0; i< arrSize; ++i) {
    local_sum += pArr[i];
  }
  return local_sum;
}
template<typename T>
T Max(const T *pArr, size_t arrSize) {
  T local_max {pArr[0]};
  for (size_t i=1; i< arrSize; ++i) {
    local_max = local_max > pArr[i] ? local_max : pArr[i];
  }
  return local_max;
}
template<typename T>
std::pair<T,T> MinMax(const T *pArr, size_t arrSize) {
  T local_max {pArr[0]};
  T local_min {pArr[0]};
  for (size_t i=1; i< arrSize; ++i) {
    local_max = local_max > pArr[i] ? local_max : pArr[i];
    local_min = local_min < pArr[i] ? local_min : pArr[i];
  }
  return std::make_pair(local_min,local_max);
}
int main() {
  std::cout << Add(1,3) << std::endl;
  std::cout << Add(1.f,3.f) << std::endl;
  size_t sArr = 3;
  int* iArr = new int[sArr];
  iArr[0] = 1; iArr[1] = 5; iArr[2] = 2;
  float* fArr = new float[sArr];
  fArr[0] = 1.f; fArr[1] = 5.f; fArr[2] = 2.f;
  std::cout << ArraySum(iArr, sArr) << std::endl;
  std::cout << ArraySum(fArr, sArr) << std::endl;
  std::cout << Max(iArr, sArr) << std::endl;
  std::cout << Max(fArr, sArr) << std::endl;
  auto p1 = MinMax(iArr, sArr);
  auto p2 = MinMax(fArr, sArr);
  std::cout << p1.first << " " << p1.second << std::endl;
  std::cout << p2.first << " " << p2.second << std::endl;
  delete[] iArr;
  delete[] fArr;
  return 0;
}
```

### 200. Template argument deduction & instantiation
- Template instantiation
  - A template function or class only acts as a blueprint
  - The compiler generates code from the blueprint at compile time
  - Known as template instantiation
  - Occurs implicitly when
    - a function template is invoked
    - taking address of a function template
      - `int (*pfn)(int, int) = find_max;`
    - using explicit instantiation
    - creating explicit specialization
- Define in header file
  - When defined in a cpp source, the object file will be empty if there is no instantiation
- Over-riding argument type deduction
```cpp
template<typename T>
T find_max(T a, T b) {
  return a>b ? a: b;
}
...
find_max<double>(3, 1.1f);
```
- `find_max<double>()` will override the argument type as double

### 202. Explicit specialization
- `char b {'B'}`: works OK
- `char *b {'B'}`: NOT allowed
- `char *b {"B"}`: NOT allowed
- `const char *b {"B"}`: works OK
```cpp
  std::cout << find_max('a','b') << std::endl; // prints b
  char b {'B'}; char a {'A'};  
  std::cout << find_max(a,b) << std::endl; // prints B
  const char* pb {"B"}; const char* pa {"A"};  
  std::cout << find_max(pa,pb) << std::endl; // prints A due to comparison of the address, not value
```
- Explicit specialization
  - Specialized template for a particular type
  - Provides correct semantics for some datatype
  - Or provides an algorithm optimally for a specific type
  - Explicitly specialized functions must be defined in a .cpp file
```cpp
// Explicit instantiation
template char find_max(char a, char b);
// Explicit specialization
template<> const char* find_max(const char* a, const char* b) {
  return strcmp(a,b) > 0 ? a : b;
}
```
- Note that we need `template<>` in the beginning then redefine the function

### 203. Non-type template arguments
- In template definition, actual data type instead of `typename` then the argument becomes the function parameter
  - It is `constexpr` and a regular variable is NOT allowed
    - Addresses, references, integrals, nullptr, enums
      - `std::string msg` is not allowed but `std::string &msg` will work
      - https://stackoverflow.com/questions/5687540/non-type-template-parameters
    - Must be defined at compile time
    - Used by std::begin & std::end functions
  - This can be used to deduce the size of a static array
    - `template<typename T, size_t arrSize> T ArraySum(T (&pArr)[arrSize]) {` then calling `ArraySum(iArr)` will map the data type of `iArr` into T (typename), and then the size of `iArr`will be mapped into `arrSize`
    - Ref: https://stackoverflow.com/questions/3368883/how-does-this-size-of-array-template-function-work
```cpp
#include<iostream>
template<int myInt>
void Print() {
  std::cout << myInt << std::endl;
}
int main() {  
  Print<3>(); // works OK
  //int i=3; Print<i>();  // compile fails
  const int i=3; Print<i>(); // works OK
  return 0;
}
```

### 204. Assignment III
- Using a reference instead of a pointer
```cpp
#include <iostream>
template<typename T, size_t arrSize>
T ArraySum(T (&pArr)[arrSize]) {
  T local_sum {};
  for(size_t i=0; i< arrSize; ++i) {
    local_sum += pArr[i];
  }
  return local_sum;
}
int main() {
  size_t sArr = 3;
  int iArr[] {1,5,2};
  float fArr[] {1.f,5.f,2.f};  
  std::cout << ArraySum(iArr) << std::endl;
  std::cout << ArraySum(fArr) << std::endl;
  return 0;
}
```
  - Note that iArr[] is an array, not a pointer
  - **We don't need the size of array as the second argument**
  - The size of Array is taken as non-type template argument (?)
- Specialize for an array of strings (const char *)
  - Q: How to define return type? If the return type is const char for the Sum(), then only one char is returned.
- Specialize for an array of std::strings

### 205. Perfect forwarding - Part I (C++11)
- When a class object is initialized, arguments could be R-value or L-value, and appropriate constructors must be provided, requiring the overloading of many combinations - overload explosion
```cxx
#include<iostream>
#include<string>
class Employee {
  std::string m_Name;
  int m_ID;
public:
  Employee(const std::string &name, const int &id): m_Name{name}, m_ID{id}
    { std::cout << m_ID << ": param constructor\n";}
  Employee(std::string &&name, int &&id): m_Name{name}, m_ID{std::move(id)}
    { std::cout << m_ID << ": R-value constructor\n";}
};
int main() {
  Employee emp1{"Jane", 123}; // R-valueconstructor
  std::string s1 = "Tom";
  Employee emp2{s1, 456};    // param constructor
  Employee emp3{std::string{"Kate"}, int{527}}; // R-value constructor
  return 0;
}
```

### 206. Perfect forwarding - Part II (C++11)
- Using `std::forward<T>(x)`, argument type is preserved and R-value is passed as L-value
  - Q: Why R value reference is used? 
  - A: Because some constructors are called when R-values are entered as arguments
  - This is NOT for copy/move constructor
  - When we don't know the datatype of x, we can use `std::forward<decltype(x)>(x)`
```cxx
#include<iostream>
#include<string>
class Employee {
  std::string m_Name;
  int m_ID;
public:
  template<typename T1, typename T2>
  Employee(T1 &&name, T2 && id) : m_Name{std::forward<T1>(name)}, m_ID{std::forward<T2>(id)} {std::cout << m_ID << ": constructor\n";}
};
int main() {
  Employee emp1{"Jane", 123}; // R-valueconstructor
  std::string s1 = "Tom";
  Employee emp2{s1, 456};    // param constructor
  Employee emp3{std::string{"Kate"}, int{527}}; // R-value constructor
  return 0;
}
```
- std::move vs std::forward
  - std::move: unconditionally casts to an R-value
    - L-value -> temporary
    - Deduces type automatically - std::move(x)
  - std::forward<T>: conditionally casts to an R-value only if T indicates the original argument was an R-value (otherwise keeps it an L-value)
    - L-value->L-value, R-value->R-value
    - Requires explicit template type - std::forward<T>(x)
- The above example is missing copy/move constructors. If any copy/move constructors are called, the code will not be compiled

### 207. Variadic templates - part I (C++11)
- For an array input, if the data type is changed in the middle, it will not be compiled
  - Variadic template can avoid such cases
  - Variadic templates are written like a recursive code
    - https://eli.thegreenplace.net/2014/variadic-templates-in-c/
- `...` : ellipsis
- Parameter pack: a template parameter that accepts zero or more arguments
- Using recursion, we may reach arguments one by one
```cpp
#include <iostream>
// base case function
void Print() {
  std::cout <<"reached the base function\n";
}
template<typename T, typename...Params>
void Print(T a, Params... args){
  std::cout << "calling " << a << std::endl;
  Print(args...);
}
int main() {
  Print(1, 2.5f, 3.0, "4");
  return 0;
}
```
- First argument is taken by `T a` and the left-over will be sent to next recursion, until reaching Print(), which has no argument and is the base case function
- This will produce 5 different print functions:
```assembly
00000000000009aa <Print()>:
0000000000000a52 <void Print<int, float, double, char const*>
0000000000000ac6 <void Print<float, double, char const*>(float, double, char const*)>:
0000000000000b36 <void Print<double, char const*>(double, char const*)>:
0000000000000b96 <void Print<char const*>(char const*)>:
```

### 208. Variadic templates - part II (C++11)
- Finding the size of parameter pack
```cpp
void Print(T a, Params... args){
  std::cout << sizeof...(args) << " " 
    << sizeof...(Params) << std::endl;
  Print(args...);
}
```
- To call another function using the parameter pack, use `func(args...);`

### 209. Folding Basics
- Applies a binary operator to a list of values recursively
  - Results are combined recursively, building up the final result
  - Variadic template may do similar processes over a template pack
    - But folding overloads with recursion

### 210. Fold Expressions - Unary folds
- Unary right fold: (pack op ...)
- Unary left fold: (... op pack)
- Binary right fold: (pack op ... op init)
- Binary left fold: (init op ... op pack)
```cpp
#include <iostream>
// base function
auto Sum() {  return 0; }
// variadic template function
template<typename T, typename ...Args>
auto Sum(T a, Args...args) { return a + Sum(args...);}
//Unary right fold
template<typename...Args>
auto Sum_UR(Args...args) { return (args + ...);}
//Unary left fold
template<typename...Args>
auto Sum_UL(Args...args) { return (... + args);}
int main() {
  std::cout << "Variadic: " << Sum(5,4,3,2,1) << std::endl;
  std::cout << "Unary right fold: " << Sum_UR(5,4,3,2,1) << std::endl;
  std::cout << "Unary left fold: " << Sum_UL(5,4,3,2,1) << std::endl;
  return 0;
}
```
- As there is no initial value in unary folding, empty argument will generate compiler error: `Sum_UR()` will not compile

### 211. Fold Expressions - Binary folds
```cpp
//Binary right fold
template<typename...Args>
auto Sum_BR(Args...args) { return (args + ... + 0);}
//Binary left fold
template<typename...Args>
auto Sum_BL(Args...args) { return (0+ ... + args);}
```
- operators: 
  - https://en.cppreference.com/w/cpp/language/fold (+ - * / % ^ & | = < > << >> += -= *= /= %= ^= &= |= <<= >>= == != <= >= && || , .* ->*)
  - Logical AND (&&). The value for the empty pack is true
  - Logical OR (||). The value for the empty pack is false
  - The comma operator (,). The value for the empty pack is void()
```cpp
#include <iostream>
template<typename... Args>
bool AnyOfEven(Args...args) { return(... || (args%2 == 0));}
template<typename... Args>
bool AllOfEven(Args...args) { return(... && (args%2 == 0));}
template<typename... Args, typename Predicate>
bool AnyOfP(Predicate  p, Args...args) { return(... || p(args));}
int main() {
  std::cout << "Any even? " << AnyOfEven(7,8,9) << std::endl;
  std::cout << "All even? " << AllOfEven(7,8,9) << std::endl;
  std::cout << "Any even? " << AnyOfP([](int x){return x%2==0;}, 7,8,9) << std::endl;
  return 0;
}
```

### 212. Fold Expressions - Recap
- Variadic template will generate assembly functions for every recursion but folding will generate only one function

### 213. Abbreviated Function Template C++20
- Simplifies the syntax for defining function templates
- Use auto instead of explicitly declaring a template type parameter
- Does not completely replace the traditional template
- From:
```cxx
template <typename T1, typename T2>
auto Max(T1 a, T2 b)
```
- To:
```cxx
auto Max(auto a, auto b)
```
- A sample code:
```cxx
#include <iostream>
auto sqsum(auto a, auto b) { 
  decltype(a) tmp{}; // if you need the data type info
  return a*a+b*b;
}
int main() {
  auto i=3;
  auto j=4L;
  std::cout << sqsum(i,j) << std::endl;
  return 0;
}
```
- Demo:
```bash
$ g++ -g -std=c++20 ex213.cxx 
$ objdump -t -C a.out  |grep sum
0000000000001266  w    F .text	000000000000003b              auto sqsum<float, double>(float, double)
000000000000123a  w    F .text	000000000000002c              auto sqsum<int, long>(int, long)
```
- The compilation generates two of sqsum(), using <float,double> and <int, long>
- -C option in objdump demangles the symbols

### 214. Assignment IV
- Create a factory function
```cpp
#include <iostream>
#include <string>
class Employee {
  std::string Name;
  int Id;
  int Salary;
public:
  Employee() = default;
  Employee(std::string name, int id, int salary) 
    : Name(name), Id(id), Salary(salary) { 
      std::cout << Name << Id << Salary << std::endl;
    }
  ~Employee() = default;
};
class Contact {
  std::string Name;
  long int PhoneNumber;
  std::string Address;
  std::string Email;
public:
  Contact() = default;
  Contact(std::string name, long int pn, std::string address, std::string email) 
  : Name(name), PhoneNumber(pn), Address(address), Email(email) {
    std::cout << Name << PhoneNumber << Address << Email << std::endl;
  }
  ~Contact() = default;
};
template<typename T, typename...Params> 
T* CreateObject(Params... args) {
  T* obj = new T(args...);
  return obj;
}
int main() {
  int *p1 = CreateObject<int>(5);
  std::string *s = CreateObject<std::string>();
  Employee *emp = CreateObject<Employee>("Bob", 101, 1000);
  Contact *p = CreateObject<Contact>("Joey", 123456789, "One street MA", "myEmail@altavista.com");
  return 0;
}
```

### 215. Class Templates
```cpp
#include <iostream>
template<typename T, int S>
class Stack {
  T m_Buffer[S];  
  int m_Top {-1};
public:
  void Push(const T &elem) {
    m_Buffer[++m_Top] = elem;
  }
  void Pop();
  void Print() {
    for(size_t i=0;i<=m_Top;++i) {
      std::cout << m_Buffer[i] << std::endl;
    }
  }
};
template<typename T, int S>
void Stack<T,S>::Pop() {
  --m_Top;
}
int main() {
  Stack<float,10> s1;
  s1.Push(3.f);
  s1.Push(1.f);
  s1.Print();
}
```
- When instantiate a class object, we need <> after the class name with appropriate argument
- When member functions are defined outside of class definiiton, needs `template<>` keyword

### 216. Class Template explicit Specialization - Part I
- Handling `char *` for string

### 217. Class Template explicit Specialization - Part II
- Handling `std::vector<>` for PrettyPrint

### 218. Assignment V
- PrettyPrint for vector of vector
```cpp
#include <iostream>
#include <vector>
template<typename T>
class PrettyPrinter {
	T *m_pData;
public:
	PrettyPrinter(T *data) :m_pData(data) {	}
	void Print() {		std::cout << "{" << *m_pData << "}" << std::endl;	}
	T * GetData() {		return m_pData;	}
};
//Explicit specialization of a member function should appear outside the class
template<>
void PrettyPrinter<std::vector<int>>::Print() {
	std::cout << "{";
	for (const auto &x : *m_pData) {
		std::cout << x;
	}
	std::cout << "}" << std::endl;
}
template<>
void PrettyPrinter<std::vector<std::vector<int>>>::Print() {
	std::cout << "{";
	for (const auto &x : *m_pData) {
    std::cout << "{";
		for (const auto &el : x ) {
      std::cout << el;
    }
    std::cout << "}";
	}
	std::cout << "}" << std::endl;
}
int main() {
	std::vector<int> v{ 1,2,3,4,5 };
	PrettyPrinter<std::vector<int>> pv(&v);
	pv.Print();
  std::vector<std::vector<int>> v2{ {1,2,3},{4,5,6}};
  PrettyPrinter<std::vector<std::vector<int>>> pv2(&v2);
  pv2.Print();	
	return 0;
}
```

### 219. Class Template Partial Specialization
- Allows the specialization of partial arguments, not all of them

### 220. Class Template Argument Deduction (CTAD)
- Allows argument deduction for functions/classes
- Compiler generated 
  - Ex) `std::pair p3 {2,5};` integer type is deduced by the compiler
- User-defined CTAD
```cpp
template<typename T> 
class Data {
  public:
  Data(const T &t) {...}
}
Data(const char *) -> Data<std::string>; // this is user-defined CTAD
```
- Gives a hint to compiler when `const char *` argument is loaded, `std::string` type will be used


### 221. Typedef, Type Alias & Alias Templates (C++11)
- typedef
  - Introduces a name for an existing type
    - Produces a shorter name for existing types
    - Simplifies declaration of some types
```cpp
typedef unsigned int UINT; UINT val {};
typedef long long LLONG; LLONG elem {};
typedef std::vector<std::list<Employee>> Teams;
Teams testingTeams;
Tems::iterator it = testingTeams.begin();
typedef const char *(*ErrorFn) (int);
ErrorFn pfn = GetErrorMessage;
```
- type alias (C++11)    
  - Same as typedef
    - `using <identifier>=<type>;`
  - **Can be coupled with template**
```cpp
using UINT = unsigned int; UINT val {};
using LLONG = long long; LLONG elem {};
using Teams= std::vector<std::list<Employee>>;
Teams testingTeams;
Teams::iterator it = testingTeams.begin();
using ErrorFn = const char *(*)(int);
Error pfn = GetErrorMessage;
template<typename T>
using Names = std::vector<std::list<T>>;
Names<std::string> names;
Names<int> inames;
```

### 222. Type Traits (C++11)
- can introspect
  - Find the characteristics of types at compile time
  - Transforms the properties of the type
- Useful in template metaprogramming
- Will return a boolean or a type at introspection
- is_void
- is_null_pointer
- is_integral
```cpp
#include <iostream>
#include <type_traits>
template<typename T>
T Divide(T a, T b) {
  if(std::is_floating_point<T>::value == false){
    std::cout << "Not floating point. We stop here\n";
    return 0;
  }
  return a/b;
}
int main() {
  std::cout << Divide(5,2) << std::endl;
}
```

### 223. Type Traits Suffixes (C++14/C++17)

### 224. static_assert (C++11)

### 225. Explicit Object Parameter - I (C++23)
- Declares the calling object as an explicit parameter through **this** keyword
- Gives the calling object a name
- Allows the object to be handled using normal function parameter rules
- Used to specify object's type, const/reference qualification and value category
- Syntax: 
  - `returntype Function (this Type self, ...)`
  - `template<typename T> returntype Function(this T &&self, ...)`
- **Deducing this cannot be used in constructors**
  - For efficient member function calls

### 226. Explicit Object Parameter - II (C++23)
- Instead of writing up four overloads (&, const&, &&, const&&), a single Self&& can handle them in member function calls
- From:
```cxx
#include<iostream>
#include<string>
class Person {
  std::string m_Name;
public:
  Person(const char *input) : m_Name(input) { 
    std::cout << input <<": const R-value construct\n"; }
        std::string&  getName() & {std::cout << "&\n"; return m_Name;}
  const std::string&  getName() const &{std::cout << "const&\n"; return m_Name;}
        std::string&& getName() && {std::cout << "&&\n"; return std::move(m_Name);}
  const std::string&& getName() const &&{ std::cout << "const&&\n"; return std::move(m_Name);}
};
int main() {
  Person a1 {"Alice"};
  const Person a2 {"Jane"};
  auto x = a1.getName();
  auto y = a2.getName();
  auto z = std::move(a1).getName();
  auto q = std::move(a2).getName();
  return 0;
}
```
- To:
```cxx
#include<iostream>
#include<string>
#include<utility>
class Person {
  std::string m_Name;
public:
  Person(const char *input) : m_Name(input) { 
    std::cout << input <<": const R-value construct\n"; }
  template <typename Self> auto&& getName(this Self&& self) { return std::forward<Self>(self).m_Name;}
};
int main() {
  Person a1 {"Alice"};
  const Person a2 {"Jane"};
  auto x = a1.getName();
  auto y = a2.getName();
  auto z = std::move(a1).getName();
  auto q = std::move(a2).getName();
  return 0;
}
```
- However, gcc13 at Ubuntu 24 couldn't compile this code 

### 227. Deducing this (C++23)
```cxx
class XXX {
...
  template<typename Self>
  auto && get(this Self &&self) {
    return std::forward<Self>(self).m_data;
  }
};
```

## Section 14: Concepts (C++20)

### 228. Constraints
```cxx
template<typename T>
T Divide(T a, T b) {
  static_assert(std::is_floating_point<T>::value, "Only floating number allowed");
  return a/b;
}
```
- The above code can constrain input type but static_assert is executed when Divide() function is compiled
- Using std::is_floating_point_v
```cxx
template<typename T, std::enable_if_t<std::is_floating_point_v<T>,T>=0>
T Divide(T a, T b) {
  return a/b;
}
```
- Different template type for same function signature:
```cxx
template<typename T, std::enable_if_t<std::is_integral_v<T>,T>=0>
void Process(T a) {...} // integer version: short, int, long
template<typename T, std::enable_if_t<std::is_floating_point_v<T>,T>=0>
void Process(T a) {...} // floating version: float, double, long double
```
- When compiles, the substituion `std::enable_if_t<std::is_integral_v<T>,T>` will work or nullify, yielding non-grammatical syntax like `template<typename T, =0>`. But as another overloading function will work, such substitution failure is not recognized as an error
  - SFINAE (Substitution Failure Is Not An Error)

### 229. Concepts
- A new way to apply constraints in generic code
- A set of requirements that a type must satisfy
- Requirements are checked at compile-time
- Can be re-used with multiple templates
- Better than std::enable_if
- **requires** keyword
- A constraint is a compile-time Boolean expression
- A constraint or a set of constraints can be named through the concept
- A constraint application: `template<parameter-list> requires constraint-expresion`
- A concept defintion: `template<paramter-list> concept concept-name = constraint-expression;`
- Re-using the defined concept: `template<parameter-list> requires concept-name <parameter>`
- Rewriting a divide function above:
```cxx
template<typename T>
concept FloatingPoint = std::is_floating_point_v<T>;
//
template<typename T>
requires FloatingPoint<T>
T Divide(T a, T b) {
  return a/b;
}
```

### 230. Applying Constraints
- Requires clause
```cxx
template<typename T>
requires std::is_floating_point_v<T>
T Divide(T a, T b) {
  return a/b;
}
```
- Type constraint
```cxx
template<typename T>
concept FloatingPoint = std::is_floating_point_v<T>;
//
template<FloatingPoint T>
T Divide(T a, T b) {
  return a/b;
}
```
- Trailing requires clause
```cxx
template<typename T>
concept FloatingPoint = std::is_floating_point_v<T>;
//
template<typename T>
T Divide(T a, T b) requires FloatingPoint<T> {
  return a/b;
}
```
- Constrained auto
```cxx
template<typename T>
concept FloatingPoint = std::is_floating_point_v<T>;
//
auto Divide(FloatingPoint auto a, FloatingPoint auto b) {
  return a/b;
}
```
- Actually we may use `std::floating_point` which is defined in the <concepts> header
```cxx
auto Divide(std::floating_point auto a, std::floating_point auto b) {
  return a/b;
}
```

### 231. Conjunction & Disjunction
- Constraints can be combined using && and ||
- Can be grouped using parentheses
- Disjunction // -  at least one constraint must be satisfied
- Negation ! - the constraint must not be satisfied
- Regarding `A || B`, if A is true then B is NOT evaluated (short-circuit)
```cxx
template<typename T>
T Divide(T a, T b) requires std::floating_point<T> || std::integral<T> {
  return a/b;
}
```
- Or
```cxx
template<typename T>
concept Arithmetic = std::floating_point<T> || std::integral<T>;
//
template<typename T>
T Divide(T a, T b) requires Arithmetic<T> {
  return a/b;
}
```
- Data type can be coupled with size:
```cxx
template<typename T>
T Divide(T a, T b) requires std::floating_point<T> && (sizeof(T) >=8) {// double or long double only
  return a/b;
}
```

### 232. requires Expression
- Can specify requirements on expressions and operations
  - Function call
  - Arithmetic operation
  - Member access
  - Operators
  - Syntax: `requires (T1 a, T2 b)  { one or  more requirements}`
```cxx
template<typename T>
concept Multipliable = requires (T obj) {
  obj * obj;
};
template<typename T>
concept Collection = requires (T obj) {
  obj.size();
  obj[0];
  std::cout << obj[0];
};
```

## Section 15: Lambda Expressions (C++11)

### 234. Callbacks revisited - Function pointers
```cpp
#include <iostream>
using Comparator = bool(*)(int,int);
template<typename T, int size>
void Sort(T(&arr)[size], Comparator comp) {
  for (int i=0;i<size-1;++i) {
    for (int j=0;j<size-1;++j) {
      if (comp(arr[j],arr[j+1])) {
        T temp = std::move(arr[j]);
        arr[j] = std::move(arr[j+1]);
        arr[j+1] = std::move(temp);
      }
    }
  }
}
bool Comp_asc(int x, int y) {
  return x > y;
}
bool Comp_dsc(int x, int y) {
  return x < y;
}
int main() {
  int arr[] {3,7,2,9};
  Sort(arr, Comp_dsc); 
  for (auto &x: arr) std::cout << x << std::endl;
  return 0;
}
```
- Callback as function pointer
  - Function pointers will not be inlined and might not be optimized
  - Function points would be global

### 235. Callbacks - function objects
- Instead of a function pointer, we may use a member function with operator overloaded() of class/structure (after instantiated), allowing optimization and having function state
- Function object
  - Functor
  - Object with overloaded function call operator
  - Call to overloaded function call operator resembles a global function call
    - a functor becomes a class with an overloaded operator()
  - Can be used as a callback instead of function pointers
  - More efficient than function pointers
  - Usually impplemented as structs
- Function pointer vs Function object

| Function Pointer | Function object|
|------------------|----------------|
|Invoked through a pointer    | Invoked through an object |
| Dynamic in nature           | Static in nature|
| Can be specified at runtime | Must be specified at compile time|
| Difficult to optimize       | Easy to optimize |
| Slow                        | Fast |
| Cannot store state          | Can store state |

- Steps to use functors
  - Instantiate one variable
    - Constructor may not be necessary
    - Ex) `myStruct myObj;` No () call
  - Call the instantiated functor object
    - Using an overloaded operator()
    - Can be injected as an argument, playing call back function
    - Will have a state (or pre-stored data) from the construction when instantiated

### 236. Lambda Expressions
- Defines an anonymous function object
- Syntactic sugar for a function object
- Can be passed as an argument
- Compiler handles it as a class with operator overloaded function calls
- Syntax
```
[] (<agrs>) <mutable> <exception specification> -> <return type>
{ 
}
```
- To use a single anonymous function, we need () operator to overload
```cpp
[] () { std::cout <<"hello world\n";} (); // add '()' after {...}
```
- We may define/label a lambda function object then add () to the function label when we call the function
```cpp
auto fnc = []() { std::cout << "hello world 2\n"; } ; // no '()' after {...}
fnc();  // add '()' after the function label
```
- type of fnc is a class

### 237. Lambda Internals - I
- How to define return type from Lambda expression
  - Return type will be deduced but explicitly given using `->`
  - `auto fnc = []()->double { return 3.5; } ;`
- Generic lambda
  - Similar to template function, the argument data type might be deduced using auto
```cpp
#include <iostream>
template<typename T>
struct Anonym {
  T operator() (T x, T y) const {
    return x+y;
  }
};
int main() {
  auto fnc = []()->double { return 3.5; } ;
  std::cout << fnc() << std::endl;
  auto sumLambda = [] (auto x, auto y) { return x+y;};
  Anonym<int> myFobj;
  std::cout << myFobj(5,2) << std::endl; // template function object 
  std::cout << sumLambda(5,2) << std::endl; // generic lambda
  return 0;
}
```

### 238. Lambda Internals - II

### 239. Lambda Expressions Capture List - Part I
- Instead of a structs based functor, lambda expression could be a light solution
- Capture list using `[]`
  - Pass by value
    - Use `&` to pass by reference
  - Captured variable cannot be modified
    - Using `mutable` will be able to modify the value
```cpp
#include <iostream>
#include <vector>
template<typename T, typename CB>
void ForEach(std::vector<T> v, CB ops) {
  for (auto &x: v) {
    std::cout << " " << ops(x);
  }
  std::cout << std::endl;
}
int main(){
  std::vector<int> myV = {1, -3, 2, -7, -9};
  ForEach(myV, [](auto x) { return -x;});
  ForEach(myV, [](auto x) { return std::abs(x);});
  int offset = 10;
  ForEach(myV, [offset](auto x) { return x+offset;});
  return 0;
}
```

### 240. Lambda Expressions Capture List - Part II
- Multiple captured variables: `[var, var2]() {...}`
- Multiple captured variables as reference: `[&var, &var2]() {...}`
- All local variables as values: `[=]() {...}`
- All local variables as referenes: `[&]() {...}`
- Mixed : `[=, &var]() {...}`
- All member data : `[this]() {...}`

### 241. Lambda Expressions Capture List - Part III
- Nested lambda expression
```cpp
#include <iostream>
int main(){
  [](int x) {
    x*=2;
    [](int x) {
      std::cout << x << std::endl;
    }(x); // note operator (x)
  }(5); // note operator (5)
  return 0;
}
```
- This prints `10`

### 242. Generalized Lambda Capture (C++14)
- Allows the creation of new variables in the capture clause
- The type of variables are deduced from the expression
- Those variables must be initialized
- Use `&` for a reference
- Syntax
  - `[var=expression](args)`
  - `[&var=expression](args)`
  - May need mutable to have file stream as captured list
```cpp
std::ofstream outf("file.txt");
auto write = [out=std::move(out)](int x) mutable {
  out << x ;
};
```

### 244. Capture *this & constexpr Lambda (C++17)
- Lambda functions might be used to return member data of a class
- When class object is deleted, the return value from Lambda would be null as the object is gone
- In order to avoid such case, use `[*this]` instead of ``[this]`, having copy of class data, when class object is generated on heap (using a pointer)

### 248. Assignment
- Create lambda expressions & their equivalent function objects for the following
  - T Max(T,T)
    - Lesson: When a functor is created, a constructor may not be necessary. 
    - Lesson: when template is used, the instantiated object must specify the type used
```cpp
template<typename T> struct fnctr1 {
  //T Max() {}; // No constructor necessary
  T operator() (T a, T b) const {
    return a > b ? a : b;
  }
};
...
  fnctr1<float> a_Max;
```
- Sample code
```cpp
#include <iostream>
#include <vector>
#include <iterator>
template<typename T> struct fnctr1 {
  //T Max() {}; // No constructor necessary
  T operator() (T a, T b) const {
    return a > b ? a : b;
  }
};
template<typename T> struct fnctr2 {
  bool operator() (T a, T b) const {
    return a > b ? true : false;
  }
};
template<typename T> struct fnctr3 {
  bool operator() (T a, T b) const {
    return a > b ? false : true ;
  }
};
template<typename T> struct fnctr4 {
  std::pair<T,T> operator() (T begin, T end) {
    auto minX = begin;
    auto maxX = begin;
    for (auto it = begin; it != end; ++it) {
      if (*minX > *it) minX=it;
      if (*maxX < *it) maxX=it;
    }
    std::make_pair(minX, maxX);
  }
};
int main() {
  // Assignment 1
  auto l_Max = [](auto a, auto b) {
    return a > b ? a : b;
  };
  auto l_Greater = [](auto a, auto b) {
    return a > b ? true : false;
  };
  auto l_Less = [](auto a, auto b) {
    return a > b ? false : true;
  };
  auto l_MinMax = [](auto a, auto b) {
    auto minX = a;
    auto maxX = a;
    for (auto it=a; it !=b; ++it) {
      std::cout << *it << " " << *minX << " " << *maxX << std::endl;
      if (*minX > *it) minX = it;
      if (*maxX < *it) maxX = it;      
    }
    return std::make_pair(minX, maxX);
  };
  fnctr1<float> a_Max;
  fnctr2<float> a_Greater;
  fnctr3<float> a_Less;
  std::vector<int> myV = {1, 5, 2, 11, -3, 7};
  
  std::cout << a_Max(1.1f, 2.5f) << std::endl;;
  std::cout << l_Max(1.1f, 2.5f) << std::endl;
  std::cout << a_Greater(1.1f, 2.5f) << std::endl;;
  std::cout << l_Greater(1.1f, 2.5f) << std::endl;
  std::cout << a_Less(1.1f, 2.5f) << std::endl;;
  std::cout << l_Less(1.1f, 2.5f) << std::endl;
  fnctr4<int> a_MinMax;
  auto rv =   a_MinMax(begin(myV), end(myV));
  std::cout << *(rv.first) << " " << *(rv.second) << std::endl;
  return 0;
}
```
- Q: a_MinMax() is not compiled. Why?

## Section 16: Function Wrappers (C++11)

### 249. std::function - I
- A general-purpose function wrapper
- Can store and invoke and target that can be invoked with operator() (function pointers and function objects)
- Stored object is called the target
- This target can be invoked with the same syntax through std::function object
- Invocation without a target throws std::bad_function_call exception
- Syntax: `std::function<function signature> object = {callable};`
- Needs <functional> header

### 250. std::function - II
```cxx
#include<iostream>
#include<functional>
int SQ(int x) { return x*x; }
int Add(int x, int y) { return x+y;}
int Subtract(int x, int y) { return x-y;}
struct Max {
  int operator()(int x, int y) const { return x > y ? x: y; }
};
int Operation(int x, int y, std::function<int(int,int)> callback) {
  return callback(x,y);
}
int main() {
  try { std::function<int(int)> f1 = SQ;
        std::cout << f1(3) << std::endl;
        Max m{};
        std::function<int(int,int)> f2 = m;
        std::cout << m(3,4) << std::endl;
        std::function<bool(int)>f3 = [](int x) {return x%2 ==0; };
        std::cout << "IsEven? " << f3(4) << std::endl;
        std::function<int(int,int)> g1 = Add;
        std::cout << Operation(3,5,g1) << std::endl; // callback with int(int,int)
        g1 = Subtract;
        std::cout << Operation(3,5,g1) << std::endl;
        std::cout << Operation(3,5,[](int x, int y) {return x*y; }); // callback with lambda function
  } catch (const std::exception& ex)  {
      std::cout << "Exception -> " << ex.what() << std::endl;
  }
  return 0;
}
```

### 251. std::bind - I
- Wrapper that can bind some arguments to a given function
- The arguments to the target function are represented using placeholders or directly bound to specific values
- Placeholders are represented using constant objects of unspecified type in std::placeholders namespace
  - named_1, _2, ..., _N
- Syntax: `std::bind(callable, arg1, ... argN);`  
- Can be useful when we need to change the number of arguments in a function
  - Supplying default values and creating a new std::bind object, we can reduce the function arguments requirements

### 252. std::bind - II
```cxx
#include<iostream>
#include<functional>
int Subtract(int x, int y) { return x-y;}
struct GreaterThan {
  bool operator() (int x, int y) const { return x > y; }
};
int Operation(int x, int y, std::function<int(int,int)> callback) {
  return callback(x,y);
}
int Sum3int(int x, int y, int z) { return x+y+z; }
int main() {
  std::function<int(int,int)> f = 
  std::bind(Subtract, std::placeholders::_1, std::placeholders::_2);
  std::cout << f(3,2) << std::endl;
  auto g = std::bind(Subtract, 10,3);
  std::cout << g() << std::endl; // prints 7
  auto h = std::bind(GreaterThan{}, std::placeholders::_1, std::placeholders::_2);
  std::cout << h(5,2) << std::endl;
  auto f2 = std::bind(Sum3int, std::placeholders::_1, std::placeholders::_2, 0);
  std::cout << f2(1,2) << std::endl;  
  return 0;
}
```

### 253. std::bind - III
- std::bind object can be represented using Lambda expression
  - From `std::function<int(int,int)> f = std::bind(Subtract, std::placeholders::_1, std::placeholders::_2);`
  - To `auto lmbda = [](auto &&x, auto &&y) { return Subtract(std::forward<decltype(x)>(x),std::forward<decltype(y)>(y)); };`

  
## Section 17: STL

### 254. Introduction
- Container types
  - Sequence: array, vector, list, deque, forward_list
  - Associative: set, multiset, map, multimap
  - Unordered: unordered_set, unordered_multiset, unordered_map, unordered_multimap

### 255. std::array(C++11)
- Thin wrapper ver C-style static array
- Cannot grow
- Iterator
  - Pointer like objects
  - Accesses elements by their poistion
  - Created through begin() and end() functions in the containers
    - Never dereference end(), as it is outside of the container
  - To access value, use `*itr`

### 256. std::vector
- Not good for insertion/deletion

### 257. std::deque
- Reads as `dek`
- Similar to vector but good at adding/removal from the beginning
- Not good for insertion/deletion

### 258. std::list & std::forward_list (C++11)
- std::list
  - Two way linked list
  - Good at insertion/deletion
  - No random access
    - Has to go through linked lists (use for-loop or while-loop)
  - Size info using .size()
- std::forward_list
  - One way linked list
  - No size info
    - Use distance algorithm. No member function for size
```cpp
forward_list<int> l2 = { 6, 11, 0 };
int size2 = distance(l2.begin(), l2.end());
```

### 259. Sequence Containers Demo code

### 260. std::set & std::multiset
- Implemented as a binary tree
- Stored as sorted order (ascending or descending)
- Value acts as a key
- Fast search. .find() function returns an iterator
```cpp
std::set<int> s {8,2, 1,9};
...
auto itr = s.find(2);
if (itr != s.end()) {
  std::cout << "Found \n";
} else {
  std::cout << "Not found\n";
}
```
- No random access
- Cannot modify elements directly
- Multiset allows copy

### 261. std::map & std::multimap
- Implemented as a binary tree
- key vs map
- key cannot be modified directly
- If the key doesn't exist, it will allocate with default value per type

### 263. Unordered containers (C++11) - part I
- Unordered containers
  - Associative containers implemented as hash tables
    - Hash table/hash map: data structure which maps keys to value through hash functions which compute an index
  - Values are hashed and stored in undefined order
  - Fast search , insertion/deletion but performance may vary over time
- std::unordered_set: stores values
- std::unordered_map: stores pairs
- iterators are constant

### 264. Unordered containers (C++11) - part II

### 265. std::hash (C++11)
- For user-defined containers

### 270. Structured Bindings (C++17)
- Allows initialization of multiple variables with the elements or members of an object
- The object could be object of a class/struct or an array
- For objects of classes, the member should be **public**
- The number of variables should match with the number of elements in the object
- Syntax
  - `auto [variables] = object;`
  - `<cv qualifiers> auto &[variables] = object;`
- Lesson:
  - For parametrized constructor with `Employee emp{ 123, "John"};`
    - `Employee(int i, std::string name)` works OK
    - `Employee(int i, &std::string name)` doesn't work as the "John" is R-value while `&std::string name` gets L-value
    - `Employee(int i, const &std::string name)` will accept R-value
```cpp
#include <iostream>
#include <string>
#include <map>
#include <vector>
struct Employee {
  int Id;
  std::string Name;
  Employee() = default;
  Employee(int i, std::string name) : Id(i), Name(name) {}
};
int main() {
  // passing by value
  Employee emp{ 123, "John"};
  auto [n, txt] = emp;
  std::cout << n << " " << txt << std::endl;
  // passing by reference  
  auto &[i, name] = emp;
  i++; name += " is the firstname";
  std::cout << i << " " << name << std::endl;
  // mapping of key vs value
  std::map<std::string, std::string> groupdata {
    {"firstK", "Piano"}, {"secondK", "Guitar"}
  };
  for (auto &[key, value] : groupdata) {
    std::cout << key << " " << value << std::endl;
  }
  // array to individual variables
  //std::vector<int> myV {11, 33, 22}; not working for structured bindings
  int myV[] {11,22,33};
  auto [a,b,c] = myV;
  std::cout << a << " " << b << " " << c << std::endl;
  return 0;
}
```

### 271. Big O notation & Performance of containers
- Complexity
  - Amount of time taken by an algorithm to run for input size of *n*
  - Commonly Big-O notation is used
    - O(1) : constant time
    - O(n) : linear
- Ex) Vector:
  - Index using []: O(1)
  - push_back/pop_back: O(1)
  - insert/erase/find: O(n)
  - sort: O(n*log*n)
- Summary
  - Use vector for random access, but not insertion & deletion
  - Use deque when elements need to be inserted/removed from both ends
  - Use list if frequent insertions and deletions are required
  - Use associative containers if loopkup/search is important
  - Use unordered containers if elements need not to be ordered
  - When sorting is required, use set/map

### 272. Algorithms -Part I
- STL provides algorithms for common tasks
  - Sorting, removing, searching, numeric, ...
  - More optimized than handwriting
  - Some algorithms can be customized through user-defined operations
  - Some containers provide specialized versions of algorithms
  - Use <algorithm> header

### 273. Algorithms -Part II
- Combine algorithm functions with lambda for more flexible programming
```cpp
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
class Employee {
  int m_Id;
  std::string m_Name;
  std::string m_pLang;
public:
  Employee(const int i, const std::string &Name, const std::string &Lang) 
  : m_Id(i), m_Name(Name), m_pLang(Lang) { }
  ~Employee() = default;
  const std::string & GetName() const {
    return m_Name;
  }
  const std::string & GetProgramLang() const {
    return m_pLang;
  }
  const int GetId() const {
    return m_Id;
  }
};
int main() {
  std::vector<Employee> emp { Employee {101, "John", "C++"}, 
                              Employee {201, "Amy", "Java"},
                              Employee {301, "Bob", "C++"} };
  // sorting by Name
  std::sort(emp.begin(), emp.end(), [] (const auto &e1, 
                                        const auto &e2) {
    return e1.GetName() < e2.GetName(); }); 
  for (const auto &el : emp) {
    std::cout << el.GetId() << std::endl;
  }
  // Count how many C++
  auto cppCount = std::count_if(emp.begin(), emp.end(), [](const auto &el) {
    return el.GetProgramLang() == "C++";  }  );
  std::cout << "C++ users = " << cppCount << std::endl;
  // Print user id for C++
  std::for_each(emp.begin(), emp.end(), [](const auto &el) {
    if (el.GetProgramLang() == "C++") 
      std::cout << "C++ user id= " << el.GetId() << std::endl;
  });
  return 0;
}
```

### 274. Container Changes in C++11 - Part I
- Brace list initialization
- emplace_back()
  - variadic member function
  - creates an object (if it is a container of a Class) then push_back. Same as push_back() for primitive or an existing class object

### 275. Container Changes in C++11 - Part II
- emplace_back() will invoke copy construction for a class object
  - To enable move constructor, not copy constructor, the move operator in the class must be declared with `noexcept`

### 276. Container Changes in C++11 - Part III
- vector size() vs capacity()
  - capacity() is larger than size() usually
  - shrink_fit() will match capacity() with size()
- std::string supports `.data()` like vector container  
 
### 277. Container Changes in C++11 - Part IV

### 278. Container Changes in C++11 - Part V
- emplace_hint() might be faster than emplace()

### 286. STL Project
- Contact info: First/last name, Primary phone number, secondary phone number, email id, address, company, group(friends, family, coworker, acquaintance)
- Display all contacts sorted by first or last name (users may choose)
- Display only first name with primary number
- Display contacts from the same company only
- Display contacts based on group type
- Allow contact search by first or last name
- Display count of contacts by company and group
```cpp
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
class Contact {
  std::string m_firstName, m_lastName, 
       m_primPhoneNumber, m_secPhoneNumber,
       m_emailId, m_address, m_company;
  std::unordered_map<std::string,std::string> m_group;
public:
  Contact() = default;
  Contact(std::string firstName, std::string lastName,
          std::string primPN,    std::string secPN, 
          std::string emailId,   std::string address,
          std::string company)
          : m_firstName(firstName), m_lastName(lastName), 
       m_primPhoneNumber(primPN), m_secPhoneNumber(secPN),
       m_emailId(emailId), m_address(address), m_company(company) {}
  ~Contact() = default;
  const std::string GetFName() const { return m_firstName; }
  const std::string GetLName() const { return m_lastName; }
  const std::string GetPrimaryPhoneNumber() const { return m_primPhoneNumber; }
  const std::string GetCompany() const { return m_company; }
};
int main() {
  std::vector<Contact> myV {
    Contact {"Clark", "Kent", "0123", "456", "abc@alpha", "1 street", "IBM"},
    Contact {"James", "Khan", "314", "753", "xyz@beta", "2 street", "AWS"},
    Contact {"Shaun", "Dave", "789", "135", "pi@alpha", "3 street", "IBM"} 
    };
  // sorting
  std::sort(myV.begin(), myV.end(), [] (const auto & e1, const auto &e2) { 
    return e1.GetFName() < e2.GetFName();});
  for (auto &el : myV) std::cout << el.GetFName() << std::endl;
  std::sort(myV.begin(), myV.end(), [] (const auto & e1, const auto &e2) { 
    return e1.GetLName() < e2.GetLName();});
  for (auto &el : myV) std::cout << el.GetLName() << std::endl;
  // display
  std::for_each(myV.begin(), myV.end(), [](const auto &el) {
    std::cout << el.GetFName() << " " << el.GetPrimaryPhoneNumber() << std::endl;
  });
  // Find same company only
  std::for_each(myV.begin(), myV.end(), [] (const auto &el) {
    if (el.GetCompany().compare("IBM") == 0) std::cout << el.GetFName() << " " 
      << el.GetLName() << " " << el.GetCompany() << std::endl;
  });
  return 0;
}
```

## Seciton 18: C++17 Standard Library Components

### 287. std::variant - part I
- A type safe replacement for union type
- Uses the storage of the largest member
- Members are destroyed outside of scope
- Throws `bad_variant_access` on invalid access
```cpp
#include <iostream>
#include <variant>
int main() {
  try {
    std::variant<int, std::string> v{ "hello"};
    auto val = std::get<std::string> (v);
    val = std::get<1>(v);
    auto activeIndex = v.index();
    std::cout << val << " at " << activeIndex << std::endl;
    val = std::get<0>(v); // will throw Unexpeted index
  } catch(std::exception &ex) {
    std::cout << "Exception: " << ex.what() << std::endl;
  }
  return 0;
}
```

### 288. std::variant - part II

### 289. std::variant - part III

### 290. std::any
- Type safety
  - C++ is a strongly typed language
  - Objects are declared with a specific type and that cannot be changed later
  - In some cases, we may require an object that should hold values of different types
  - This is difficult to achieve in C++, except using void*
    - But not type safe
    - No way to know the type
    - Cannot access the value in a type-safe way
    - Need to manage the object lifetime
- std::any (C++17)
  - A wrapper that can hold value of any arbitrary type
  - Replacement of void*
  - Contains both value & its type
  - The value is accessed through `any_cast<>`
  - May allocate memory on the heap
  - Throws exception of type `bad_any_cast` wrong type access
```cpp
#include <iostream>
#include <string>
#include <any>
struct Employee {
  int Id;
  std::string Name;
  Employee() = default;
  Employee(int i, std::string name) : Id(i), Name(name) {}
  ~Employee() { std::cout << "Destructed\n";}
};
int main() {
  std::any v = 5;
  std::cout << std::any_cast<int>(v) << std::endl;
  //v = "Hello"; // this will produce bad_any_cast in the any_cast<> as this is char *
  v = std::string("Hello");
  std::cout << std::any_cast<std::string>(v) <<std::endl;
  v = Employee(432,"J Johnson"); // destructed called as copy constructor was made
  v.reset(); // destructed due to reset()
  v = 5;
  auto &v2 = std::any_cast<int&> (v);
  v2 = 100;
  std::cout << std::any_cast<int> (v) << std::endl; // prints 100 as referenced
  return 0;
}
```

## Section 19: Ranges (C++20)

### 291. Algorithms & Iterators

### 292. Ranges

### 293. Ranges Algorithms Return Types & Constraints

### 294. Ranges with User-Defined Types

### 295. Projections

### 296. Views & Adaptors

### 297. More View Adapters & Pipelining

## Section 20: Low Level Concurrency (C++11)

### 299. Concurrency basics
- Can provide better user experience at GUI

### 300. Thread creation
- callable: pointer, function, lambda function ...
- std::thread
    - Accepts a callable as constructor argument
    - The callable is executed in a separated thread
    - The constructor does not wait for the thread to start

### 303. Thread synchronization using std::mutex
- If mutex is not unlocked after locked, it will hang -> deadlock

### 304. std::lock_guard
- Destructor is called when leaving the scope

### 305. std::thread functions and std::this_thread namespace

## Section 21: High Level Concurrency (Task-based Concurrency) (C++11)

### 306. Task based concurrency - part 1
```cpp
#include <future>
#include <iostream>
#include <thread>
#include <chrono>
void func1() {
    for (auto &x : {1,2,3,4,5,6,7,8,9}) {
        std::cout << "." << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
}
int main() {
    std::future<void> result = std::async(func1);
    std::cout << "downloading\n" ;
    result.get();
}
```
- Template of std::future is the return type of the function callable
- .get() waits for the thread to close
- If std::flush is not used, the print of `...` is buffered

### 307. Task based concurrency - part 2
- std::async
    - High level concurrency    
    - Executes a callable object or a function in a separate thread
    - Returns std::future object that provides access to the result of the callable
    - future<return_type> async(Callable, args)
    - future<return_type> async(launch policy, callable, args)
    - Arguments are passed by value as default
    - To pass by reference, use std::ref or std::cref for constant reference
- Launch policy
    - std::launch::deferred - the task is executed synchronously
    - std::launch::async - the task is executed asynchronously
    - Compiler dependency
    - To force std::async to execute the task asynchronously, use async launch policy explicitly
        - `std::future<void> result = std::async(std::launch::async, func1);`
- std::future
    - Used for communication b/w threads
    - Has a shared state that can be accessed from a different thread
    - Created through std::promise object
        - Created by std::async, that directly returns a future object
        - std::promise is an input channel
        - std::future is the output channel
    - The thread that reads the shared state will wait until the future is ready
    - The pair of promise/future allows safe data sharing b/w threads

### 308. Launch policies
```cpp
#include <future>
#include <iostream>
#include <thread>
#include <chrono>
int func1(const int&& count) {
    int sum{};
    for (int i=0;i<count;i++) {
        std::cout << "." << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        sum +=i;
    }
    return sum;
}
int main() {
    std::future<int> result = std::async(std::launch::async, func1, 10);
    std::cout << "downloading\n" ;
    if (result.valid()) {
        auto sum = result.get();
        std::cout << sum << std::endl;
    }
}
```

### 309. std::future wait function
- result.wait_for(4s): returns std::future_status::deferred or std::future_status::ready or std::future_status::timeout
- result.wait_until(timepoint): 

### 310. std::promise
- Provides a way to store a value or an exception
- this is called the shared state
- This state can be accessed later from another thread through a future object
- promise/future are two endpoints of a communication channel
- One operation stores a value in a promise then the other operation will retrieve it through a future asynchronously
- promise object can be used only once
```cpp
#include <future>
#include <iostream>
#include <thread>
#include <chrono>
int func1(std::promise<int> &inp) {
    auto f = inp.get_future();
    std::cout << "waiting for inp\n";
    auto count = f.get(); // up to here, it is blocked
    std::cout << "inp received\n";
    int sum{};
    for (int i=0;i<count;i++) {
        std::cout << "." << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        sum +=i;
    }
    return sum;
}
int main() {
    std::promise<int> inp;
    std::future<int> result = std::async(std::launch::async, func1, std::ref(inp));
    std::cout << "downloading\n" ;
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    inp.set_value(10);
    if (result.valid()) {
        auto sum = result.get();
        std::cout << sum << std::endl;
    }
}
```
- Note that the promise (inp) was sent even before it was assigned
    - .set_value() was applied to setup the value later

### 311. Propagating exception
- Instead of inp.set_value(), use inp.set_exception
    - `data.set_exception(std::make_exception_ptr(ex))` for `std::exception &ex`

## Section 16: C++17 Core Language Features

### 195. Deprecated and removed features

### 196. Changes
- Direct list initialization
  - Will deduce the type for one element
  - Not working for multiple elements
```cpp
auto a{1}; //OK
auto b {1,2}; // ill-formed
```

### 198. Feature test macros
- `__has_include` (C++17)
  - Can check if a header is available for inclusion or not
  - Can track the progress of partial implementation of new C++ standards
  - Can be used with `#if` & `#elif` expressions only


### 201. Nested namespace

## Section 17: C++17 Template Features

### 229. Parallel Algorithms - part I
- C++17 provides overloads to STL algorithms with parallel execution
  - Using execution policy
- Execution policies
  - All execution policies existing in <execution> header and in std::execution namespace
  - Each of the policy is an individual type
  - sequenced_policy - seq
  - parallel_policy - par
    - Might use threads from a thread pool
  - parallel_unsequenced_policy - par_unseq 
    - Execution may be parallellized, vectorized or migrated across threads    

### 230. Parallel Algorithms - part II

### 231. Parallel Algorithms - part III
- Exception handling
  - If an element access function throws an exception which is not handled, all parallel algorithms call std::terminate
    - In the sequential execution as well
  - If we need to handle exception, use standard algorithm, which is non-prallel
  - Parallel algorithm may throw std::bad_alloc if they fail to acquire memory during execution
