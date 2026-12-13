// Selection adapted from gcao/KataGo 38e31dd, cpp/search/searchexplorehelpers.cpp.
// Copyright 2019 David J Wu and other contributors. See LICENSE.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "game/board.h"
#include <cmath>
#include <memory>
#include <unordered_set>

namespace py = pybind11;
namespace {
struct Node;
struct Edge {
  int action;
  double prior;
  std::unique_ptr<Node> child;
};

struct Node {
  // Python handle only for the broker boundary. No Python operations in selection.
  py::object state;
  std::vector<Edge> edges;
  int visits = 0;
  double sum = 0, squares = 0, neural = 0;
  bool terminal = false;

  void add(double value) {
    ++visits;
    sum += value;
    squares += value * value;
  }

  Edge& select(bool root) {
    // Unit sample weights, side-to-move statistics. Count the initial NN
    // observation in the parent mean but not in totalChildWeight.
    const double weight = visits - 1;
    const double mean = sum / visits;
    double mass = 0;
    for (const auto& edge : edges)
      if (edge.child) mass += edge.prior;
    mass = std::min(1., mass);
    const double fpu = mass * mean + (1 - mass) * neural
                     - (root ? .1 : .2) * std::sqrt(mass);
    const double variance = ((mean * mean + .16) * 2 + squares) / (visits + 1)
                          - mean * mean;
    const double sigma = visits == 1 ? .4 : std::sqrt(std::max(0., variance));
    const double scale = (.9 + .4 * std::log1p(weight / 500.))
                       * (1 + .85 * (sigma / .4 - 1)) * std::sqrt(weight + .01);
    double best = -INFINITY;
    Edge* choice = nullptr;
    for (auto& edge : edges) {
      const int n = edge.child ? edge.child->visits : 0;
      const double q = n ? -edge.child->sum / n : fpu;
      const double score = q + scale * edge.prior / (1 + n);
      if (score > best) {
        choice = &edge;
        best = score;
      }
    }
    if (!choice) throw std::logic_error("No selectable GNS child");
    return *choice;
  }

  py::tuple snapshot() const {
    py::list children;
    for (const auto& e : edges)
      children.append(py::make_tuple(e.action, e.prior, e.child ? py::object(e.child->snapshot()) : py::none()));
    return py::make_tuple(state, visits, sum, squares, neural, terminal, children);
  }

  void restore(py::tuple data, int points) {
    if (data.size() != 7) throw std::invalid_argument("Invalid GNS node");
    state = data[0];
    visits = data[1].cast<int>();
    sum = data[2].cast<double>();
    squares = data[3].cast<double>();
    neural = data[4].cast<double>();
    terminal = data[5].cast<bool>();
    for (auto item : data[6]) {
      auto row = item.cast<py::tuple>();
      if (row.size() != 3) throw std::invalid_argument("Invalid GNS edge");
      int a = row[0].cast<int>();
      if (a < 0 || a > points) throw std::invalid_argument("Invalid GNS action");
      edges.push_back({a, row[1].cast<double>(), nullptr});
      if (!row[2].is_none()) {
        edges.back().child = std::make_unique<Node>();
        edges.back().child->restore(row[2].cast<py::tuple>(), points);
      }
    }
  }
};

struct Hasher {
  size_t operator()(Hash128 key) const { return key.hash0; }
};

class Tree {
  int size, points;
  Board board;
  std::unordered_set<Hash128, Hasher> history;
  std::unique_ptr<Node> root = std::make_unique<Node>();
  std::vector<Node*> path;
  int player, passes;

  Loc loc(int a) const {
    return a == points ? Board::PASS_LOC : Location::getLoc(a % size, a / size, size);
  }

  void backup(double value) {
    for (auto i = path.rbegin(); i != path.rend(); ++i) {
      (*i)->add(value);
      value = -value;
    }
    path.clear();
  }

 public:
  explicit Tree(int n) : size(n), points(0) {
    if (n != 9 && n != 13 && n != 16 && n != 19)
      throw std::invalid_argument("Unsupported GNS board");
    points = n * n;
  }

  void start(py::object state, const std::vector<int>& stones,
             const std::vector<std::vector<int>>& past, int pla, int consecutive) {
    if (int(stones.size()) != points || (pla != 1 && pla != 2) || consecutive < 0 || consecutive > 1)
      throw std::invalid_argument("Bad GNS root");
    path.clear();
    board = Board(size, size);
    player = pla;
    passes = consecutive;
    history.clear();
    for (const auto& row : past) {
      if (int(row.size()) != points) throw std::invalid_argument("Bad history");
      auto hash = board.pos_hash;
      for (int i = 0; i < points; ++i) {
        if (row[i] < 0 || row[i] > 2) throw std::invalid_argument("Bad color");
        if (row[i]) hash ^= Board::ZOBRIST_BOARD_HASH[loc(i)][row[i]];
      }
      history.insert(hash);
    }
    for (int i = 0; i < points; ++i)
      if (stones[i] && !board.setStone(loc(i), stones[i])) throw std::invalid_argument("Bad stone");
    for (int i = 0; i < points; ++i)
      if (board.colors[loc(i)] != stones[i]) throw std::invalid_argument("Invalid chain");
    if (!history.count(board.pos_hash)) throw std::invalid_argument("Missing root history");
    root->state = state;
  }

  // Return one broker request or a terminal leaf. Repeated terminal hits
  // complete without crossing the interpreter boundary for adjudication.
  py::object descend() {
    if (!path.empty() || !root->state) throw std::logic_error("GNS not ready");
    Board b = board;
    Player pla = player;
    int pass = passes;
    std::vector<Hash128> recent;
    Node* node = root.get();
    path.push_back(node);
    while (!node->edges.empty()) {
      Edge& edge = node->select(node == root.get());
      const Loc move = loc(edge.action);
      if (!b.isLegalIgnoringKo(move, pla, false)) throw std::logic_error("Illegal GNS edge");
      b.playMoveAssumeLegal(move, pla);
      pass = move == Board::PASS_LOC ? pass + 1 : 0;
      if (!pass) recent.push_back(b.pos_hash);
      pla = getOpp(pla);
      if (!edge.child) edge.child = std::make_unique<Node>();
      node = edge.child.get();
      path.push_back(node);
    }
    if (node->terminal) {
      backup(node->neural);
      return py::none();
    }
    std::vector<int> colors(points);
    for (int a = 0; a < points; ++a) {
      colors[a] = b.colors[loc(a)];
      if (pass == 2 || !b.isLegalIgnoringKo(loc(a), pla, false)) continue;
      const auto after = b.getPosHashAfterMove(loc(a), pla);
      if (!history.count(after) && std::find(recent.begin(), recent.end(), after) == recent.end())
        node->edges.push_back({a, 0, nullptr});
    }
    if (pass != 2) node->edges.push_back({points, 0, nullptr});
    std::vector<int> legal;
    std::vector<bool> mask(points + 1);
    for (auto& edge : node->edges) {
      legal.push_back(edge.action);
      mask[edge.action] = true;
    }
    return py::make_tuple(path.size() == 1 ? py::none() : path[path.size()-2]->state,
                          colors, int(pla), pass, legal, mask);
  }

  void priors(const std::vector<double>& policy) {
    if (int(policy.size()) != points + 1) throw std::invalid_argument("Policy shape");
    for (double p : policy)
      if (!std::isfinite(p) || p < 0) throw std::invalid_argument("Bad policy");
    auto& edges = path.empty() ? root->edges : path.back()->edges;
    double total = 0;
    for (auto& e : edges) total += policy[e.action];
    if (!std::isfinite(total)) throw std::invalid_argument("Policy overflow");
    for (auto& e : edges) e.prior = total ? policy[e.action] / total : 1. / edges.size();
  }

  void finish(py::object state, double value) {
    if (path.empty() || !std::isfinite(value) || std::abs(value) > 1)
      throw std::invalid_argument("Invalid GNS backup");
    auto leaf = path.back();
    leaf->state = state;
    leaf->neural = value;
    leaf->terminal = leaf->edges.empty();
    backup(value);
  }

  py::tuple result() const {
    std::vector<int> visits(points + 1);
    std::vector<double> values(points + 1);
    for (const auto& e : root->edges) {
      if (!e.child) continue;
      visits[e.action] = e.child->visits;
      values[e.action] = -e.child->sum / e.child->visits;
    }
    return py::make_tuple(visits, values);
  }

  py::object advance(int action) {
    if (!path.empty()) throw std::logic_error("Unfinished search");
    for (auto& e : root->edges) {
      if (e.action == action && e.child && !e.child->terminal) {
        auto child = std::move(e.child);
        root = std::move(child);
        return root->state;
      }
    }
    return py::none();
  }

  py::tuple snapshot() const {
    if (!path.empty()) throw std::logic_error("Unfinished search");
    return py::make_tuple(size, root->snapshot());
  }
  static Tree restore(py::tuple data) {
    if (data.size() != 2) throw std::invalid_argument("Invalid GNS snapshot");
    Tree tree(data[0].cast<int>());
    tree.root->restore(data[1].cast<py::tuple>(), tree.points);
    return tree;
  }
};
}

PYBIND11_MODULE(_gns, m) {
  Board::initHash();
  py::class_<Tree>(m, "Tree")
    .def(py::init<int>()).def("start", &Tree::start).def("descend", &Tree::descend)
    .def("priors", &Tree::priors).def("finish", &Tree::finish).def("result", &Tree::result)
    .def("advance", &Tree::advance).def(py::pickle([](const Tree& t) { return t.snapshot(); }, &Tree::restore));
}
