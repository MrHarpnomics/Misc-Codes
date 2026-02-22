import random
import matplotlib.pyplot as plt

class AmericanRoulette:
    """Simulates an American roulette wheel with 18 red, 18 black, 2 green"""
    
    def __init__(self):
        # American roulette: numbers 1-36 plus 0 and 00
        self.red_numbers = [1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36]
        self.black_numbers = [2, 4, 6, 8, 10, 11, 13, 15, 17, 20, 22, 24, 26, 28, 29, 31, 33, 35]
        self.green_numbers = [0, 37]  # 0 and 00 (representing 00 as 37)
        
    def spin(self):
        """Spin the wheel and return the color result"""
        result = random.randint(0, 37)  # 0-37 where 37 represents 00
        
        if result in self.green_numbers:
            return 'green'
        elif result in self.red_numbers:
            return 'red'
        else:
            return 'black'

class MartingaleSimulator:
    """Simulates the Martingale betting strategy"""
    
    def __init__(self, initial_bankroll=1000, base_bet=2, max_bet=500):
        self.initial_bankroll = initial_bankroll
        self.bankroll = initial_bankroll
        self.base_bet = base_bet
        self.max_bet = max_bet
        self.current_bet = base_bet
        self.roulette = AmericanRoulette()
        
        # Statistics tracking
        self.history = []
        self.bankroll_history = [initial_bankroll]
        self.bet_history = []
        self.wins = 0
        self.losses = 0
        self.max_consecutive_losses = 0
        self.current_consecutive_losses = 0
        
    def place_bet(self):
        """Place a bet on red using Martingale strategy"""
        if self.bankroll < self.current_bet:
            return False  # Can't afford the bet
        
        # Spin the wheel
        result = self.roulette.spin()
        
        # Record the bet
        self.bet_history.append(self.current_bet)
        
        # Check if we won
        if result == 'red':
            # Win! Payout is 1:1
            self.bankroll += self.current_bet
            self.wins += 1
            self.history.append(('WIN', self.current_bet, result, self.bankroll))
            
            # Reset bet to base after win
            self.current_bet = self.base_bet
            
            # Reset consecutive loss counter
            self.current_consecutive_losses = 0
            
        else:
            # Loss
            self.bankroll -= self.current_bet
            self.losses += 1
            self.history.append(('LOSS', self.current_bet, result, self.bankroll))
            
            # Double the bet (Martingale strategy)
            self.current_bet = min(self.current_bet * 2, self.max_bet)
            
            # Track consecutive losses
            self.current_consecutive_losses += 1
            self.max_consecutive_losses = max(self.max_consecutive_losses, 
                                            self.current_consecutive_losses)
        
        self.bankroll_history.append(self.bankroll)
        return True
    
    def simulate(self, num_spins=100):
        """Run the simulation for a specified number of spins"""
        print(f"Starting simulation with ${self.bankroll} bankroll")
        print(f"Base bet: ${self.base_bet}, Max bet: ${self.max_bet}")
        print("-" * 60)
        
        for spin in range(1, num_spins + 1):
            if not self.place_bet():
                print(f"\nBankrupt after {spin-1} spins! Cannot afford bet of ${self.current_bet}")
                break
                
            # Print every 10th spin or important events
            if spin % 1 == 0 or self.history[-1][0] == 'LOSS' and self.current_bet >= 1:
                result_type, bet_amount, color, new_bankroll = self.history[-1]
                print(f"Spin {spin:3d}: Bet ${bet_amount:4.0f} on RED, got {color:5s} - {result_type:4s} | Bankroll: ${new_bankroll:6.0f}")
        
        self.print_statistics()
        
    def print_statistics(self):
        """Print simulation statistics"""
        print("\n" + "=" * 60)
        print("SIMULATION STATISTICS")
        print("=" * 60)
        print(f"Total spins: {len(self.history)}")
        print(f"Wins: {self.wins} ({self.wins/len(self.history)*100:.1f}%)")
        print(f"Losses: {self.losses} ({self.losses/len(self.history)*100:.1f}%)")
        print(f"Starting bankroll: ${self.initial_bankroll}")
        print(f"Final bankroll: ${self.bankroll}")
        print(f"Net profit/loss: ${self.bankroll - self.initial_bankroll}")
        print(f"Max consecutive losses: {self.max_consecutive_losses}")
        print(f"Highest bet placed: ${max(self.bet_history)}")
        print(f"Lowest bankroll: ${min(self.bankroll_history)}")
        print(f"Highest bankroll: ${max(self.bankroll_history)}")
        
        # Calculate theoretical probability
        print("\n" + "-" * 60)
        print("THEORETICAL PROBABILITIES:")
        print(f"Probability of red: 18/38 = {18/38*100:.2f}%")
        print(f"Probability of not-red: 20/38 = {20/38*100:.2f}%")
        print(f"House edge: {(20-18)/38*100:.2f}%")
    
    def plot_results(self):
        """Create visualization of the simulation"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Bankroll over time
        ax1.plot(self.bankroll_history, linewidth=2)
        ax1.axhline(y=self.initial_bankroll, color='r', linestyle='--', 
                   label=f'Starting bankroll (${self.initial_bankroll})')
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax1.set_xlabel('Spin Number')
        ax1.set_ylabel('Bankroll ($)')
        ax1.set_title('Bankroll Over Time - Martingale Strategy on American Roulette')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bet amounts over time
        ax2.plot(self.bet_history, linewidth=1, color='orange')
        ax2.set_xlabel('Spin Number')
        ax2.set_ylabel('Bet Amount ($)')
        ax2.set_title('Bet Amounts Over Time (Doubling After Losses)')
        ax2.set_yscale('log')  # Log scale to better show the doubling pattern
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('martingale_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("\nChart saved as 'martingale_results.png'")

def run_multiple_sessions(num_sessions=10, spins_per_session=100):
    """Run multiple sessions to see long-term results"""
    print("\n" + "=" * 60)
    print(f"RUNNING {num_sessions} SESSIONS OF {spins_per_session} SPINS EACH")
    print("=" * 60)
    
    results = []
    bankruptcies = 0
    
    for session in range(1, num_sessions + 1):
        sim = MartingaleSimulator(initial_bankroll=1000, base_bet=1, max_bet=500)
        
        # Run simulation quietly
        for _ in range(spins_per_session):
            if not sim.place_bet():
                bankruptcies += 1
                break
        
        profit = sim.bankroll - sim.initial_bankroll
        results.append(profit)
        
        print(f"Session {session:2d}: Final bankroll ${sim.bankroll:6.0f} | "
              f"Profit/Loss: ${profit:+6.0f} | "
              f"Max consecutive losses: {sim.max_consecutive_losses}")
    
    # Summary statistics
    profitable_sessions = sum(1 for r in results if r > 0)
    print("\n" + "-" * 60)
    print("SUMMARY ACROSS ALL SESSIONS:")
    print(f"Profitable sessions: {profitable_sessions}/{num_sessions} "
          f"({profitable_sessions/num_sessions*100:.1f}%)")
    print(f"Bankruptcies: {bankruptcies}")
    print(f"Average profit/loss: ${sum(results)/len(results):.2f}")
    print(f"Total profit/loss: ${sum(results):.2f}")
    print(f"Best session: ${max(results):+.2f}")
    print(f"Worst session: ${min(results):+.2f}")

# Main execution
if __name__ == "__main__":
    print("AMERICAN ROULETTE MARTINGALE STRATEGY SIMULATOR")
    print("=" * 60)
    print("Strategy: Always bet on RED, double bet after each loss")
    print("=" * 60)
    
    # Single detailed session
    print("\n1. SINGLE DETAILED SESSION (100 spins):")
    print("-" * 60)
    sim = MartingaleSimulator(initial_bankroll=1000, base_bet=1, max_bet=500)
    sim.simulate(num_spins=100)
    sim.plot_results()
    
    
    # Multiple sessions for statistical analysis
    print("\n2. MULTIPLE SESSIONS ANALYSIS:")
    run_multiple_sessions(num_sessions=1, spins_per_session=100)
    
    # Warning about the Martingale system
    print("\n" + "=" * 60)
    print("⚠️  WARNING ABOUT THE MARTINGALE SYSTEM:")
    print("=" * 60)
    print("The Martingale system seems attractive but has serious flaws:")
    print("1. Table limits prevent infinite doubling")
    print("2. Required bankroll grows exponentially with losing streaks")
    print("3. The house edge (5.26% in American roulette) ensures long-term losses")
    print("4. Risk of catastrophic loss is high relative to potential gains")
    print("\nRemember: No betting system can overcome the house edge!")