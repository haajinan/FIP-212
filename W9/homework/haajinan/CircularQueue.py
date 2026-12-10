class CircularQueue:
    def __init__(self, capacity=5):
        self.items = [None] * capacity
        self.capacity = capacity
        self.front = self.rear = 0
        self.count = 0

    def enqueue(self, item):
        if self.count == self.capacity:
            return  
        self.items[self.rear] = item
        self.rear = (self.rear + 1) % self.capacity     
        self.count += 1

    def dequeue(self):
        if self.count == 0:
            return None 
        item = self.items[self.front]
        self.front = (self.front + 1) % self.capacity   
        self.count -= 1
        return item
