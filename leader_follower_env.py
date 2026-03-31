import numpy as np

def wrap_to_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],[s, c]])

class LeaderFollowerUSVEnv:
    def __init__(self,
                 N=6,
                 dt=0.1,
                 L=1.0,
                 v_max=2.0,
                 a_max=0.8,
                 delta_max=np.deg2rad(25),
                 R_ship=0.4,
                 safe_margin=0.2,
                 world_bounds=(-5, 35, -15, 15),
                 leader_goal=(30.0, 0.0),
                 goal_radius=0.8,
                 max_steps=800,
                 seed=0,
                 formation="vee",
                 bounds_buffer=0.5,
                 debug=False):

        self.N=N; self.dt=dt; self.L=L
        self.v_max=v_max; self.a_max=a_max; self.delta_max=delta_max
        self.R_ship=R_ship
        self.safe_dist=2*R_ship + safe_margin
        self.world_bounds = world_bounds
        self.bounds_buffer = bounds_buffer
        self.debug = debug
        self.leader_goal=np.array(leader_goal, float)
        self.goal_radius=goal_radius
        self.max_steps=max_steps
        self.rng=np.random.default_rng(seed)
        self.offsets_goal_frame=self._make_offsets(N, formation)
        self.reset()


    def _make_offsets(self, N, formation):
        offsets=np.zeros((N,2), float)
        spacing_y=1.5; spacing_x=2.0
        if N==1: return offsets
        if formation=="line_abreast":
            k=np.arange(N)-(N-1)/2.0
            offsets[:,1]=k*spacing_y
            offsets[0]=0.0
        elif formation=="column":
            for i in range(1,N):
                offsets[i]=np.array([-i*spacing_x,0.0])
        elif formation=="vee":
            offsets[0]=0.0
            step=0
            for i in range(1,N):
                step += 1
                side = -1 if (i % 2 == 0) else 1
                offsets[i]=np.array([-step*spacing_x, side*step*(spacing_y*0.7)])
        else:
            raise ValueError("Unknown formation")
        offsets[0]=np.array([0.0,0.0])
        return offsets

    def reset(self):
        self.t=0.0; self.k=0
        self.psi_goal=0.0
        Rg=rot(self.psi_goal)
        self.goals=self.leader_goal[None,:] + (self.offsets_goal_frame @ Rg.T)
        xmin, xmax, ymin, ymax = self.world_bounds


        g = self.goals
        out_goal = np.any((g[:, 0] < xmin) | (g[:, 0] > xmax) | (g[:, 1] < ymin) | (g[:, 1] > ymax))
       # if out_goal:
           # print("GOAL OUT OF BOUNDS!", "world_bounds=", self.world_bounds, "goals=", g)
        self.goals[:, 0] = np.clip(self.goals[:, 0], xmin + 1e-3, xmax - 1e-3)
        self.goals[:, 1] = np.clip(self.goals[:, 1], ymin + 1e-3, ymax - 1e-3)


        # --- init positions: place whole formation inside world bounds ---
        jitter = 0.2
        offsets = (self.offsets_goal_frame @ Rg.T)

        # Choose a base so that (base + offsets) fits within bounds with a margin

        margin = 2.0  # leave some room from borders

        off_min = offsets.min(axis=0)
        off_max = offsets.max(axis=0)

        base_low = np.array([xmin + margin, ymin + margin]) - off_min
        base_high = np.array([xmax - margin, ymax - margin]) - off_max

        # If margin too strict for given bounds/formation, relax safely
        if np.any(base_low > base_high):
            base_low = np.array([xmin + 0.5, ymin + 0.5]) - off_min
            base_high = np.array([xmax - 0.5, ymax - 0.5]) - off_max

        base = self.rng.uniform(low=base_low, high=base_high).astype(np.float32)

        self.p = base[None, :] + offsets + self.rng.normal(scale=jitter, size=(self.N, 2))

        self.psi = self.rng.normal(scale=np.deg2rad(5), size=(self.N,))
        self.v = np.clip(1.0 + self.rng.normal(scale=0.1, size=(self.N,)), 0.0, self.v_max)

        self.log={"p":[self.p.copy()],
                  "psi":[self.psi.copy()],
                  "v":[self.v.copy()],
                  "a":[],
                  "goals":self.goals.copy()}
        return self._obs()


    def _obs(self):
        return {"p":self.p.copy(),
                "psi":self.psi.copy(),
                "v":self.v.copy(),
                "goals":self.goals.copy(),
                "t":self.t,
                "step":self.k}

    def _in_bounds(self):
        xmin, xmax, ymin, ymax = self.world_bounds
        b = self.bounds_buffer
        return np.all(
            (self.p[:, 0] >= xmin - b) & (self.p[:, 0] <= xmax + b) &
            (self.p[:, 1] >= ymin - b) & (self.p[:, 1] <= ymax + b)
        )

    def collided(self):
        """Return (col: bool, pairs: list[tuple[int,int]], ids: list[int])"""
        pairs = []
        for i in range(self.N):
            for j in range(i + 1, self.N):
                if np.linalg.norm(self.p[i] - self.p[j]) < 2 * self.R_ship:
                    pairs.append((i, j))
        if not pairs:
            return False, [], []
        ids = sorted(set([i for ij in pairs for i in ij]))
        return True, pairs, ids

    def arrived_mask(self):
        d=np.linalg.norm(self.p-self.goals, axis=1)
        return d<=self.goal_radius

    def all_arrived(self):
        return bool(np.all(self.arrived_mask()))

    def step(self, action):
        action=np.asarray(action, float)
        assert action.shape==(self.N,2)
        delta=np.clip(action[:,0], -self.delta_max, self.delta_max)
        acc=np.clip(action[:,1], -self.a_max, self.a_max)

        yaw_rate = (self.v/self.L) * np.tan(delta)
        self.psi = wrap_to_pi(self.psi + yaw_rate*self.dt)
        self.v = np.clip(self.v + acc*self.dt, 0.0, self.v_max)

        self.p[:,0] += self.v*np.cos(self.psi)*self.dt
        self.p[:,1] += self.v*np.sin(self.psi)*self.dt

        self.t += self.dt; self.k += 1

        self.log["p"].append(self.p.copy())
        self.log["psi"].append(self.psi.copy())
        self.log["v"].append(self.v.copy())
        self.log["a"].append(np.stack([delta, acc], axis=1))

        col, col_pairs, col_ids = self.collided()

        arr=self.all_arrived()
        out=not self._in_bounds()
        timeout=self.k>=self.max_steps
        done = col or arr or out or timeout

        info = {
            "collided": col,
            "collision_pairs": col_pairs,  # list of (i,j)
            "collision_ids": col_ids,  # list of agents involved
            "arrived": arr,
            "out_of_bounds": out,
            "timeout": timeout,
            "arrived_mask": self.arrived_mask(),
        }

        reward=0.0
        return self._obs(), reward, done, info
