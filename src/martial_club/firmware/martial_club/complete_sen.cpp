#include <micro_ros_arduino.h>
#include <AccelStepper.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <rcl/rcl.h>
#include <rcl/error_handling.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <geometry_msgs/msg/twist.h>
#include <std_msgs/msg/float32_multi_array.h>
#include <std_msgs/msg/u_int8.h>
#include <std_msgs/msg/bool.h>            // ── NEW: proximity message type

// ── Drive pins ───────────────────────────────────────────────────────────────
#define LEFT_PWM_PIN   25
#define LEFT_DIR_PIN   16
#define RIGHT_PWM_PIN  26
#define RIGHT_DIR_PIN  17
#define LED_BUILTIN    2

// ── Arm pins ─────────────────────────────────────────────────────────────────
#define STEP_PIN       33
#define DIR_PIN        13
#define RELAY_PIN      14

// ── Proximity sensor ─────────────────────────────────────────────────────────
#define SENSOR_PIN     34                 // ── NEW: LOW = object detected
#define SENSOR_POLL_MS 100                // ── NEW: poll period (ms)

// ── PCA9685 servo driver ──────────────────────────────────────────────────────
#define SERVO_FREQ       50
#define SERVO_PULSE_MIN  102              // ~0.5 ms at 50 Hz
#define SERVO_PULSE_MAX  512              // ~2.5 ms at 50 Hz
#define SERVO_TOGGLE_CH  3               // spear servo channel on PCA9685

// ── LEDC PWM config (ESP32 Arduino core 3.x: no channel numbers needed) ──────
#define PWM_FREQ       20000
#define PWM_RESOLUTION 8

// ── Drive geometry ────────────────────────────────────────────────────────────
#define LEFT_MOTOR_DIR   (-1)   // left motor wired inverted — matches working reference firmware
#define RIGHT_MOTOR_DIR  (+1)
#define TRACK_WIDTH      0.775f
#define MAX_WHEEL_VEL    1.170f
#define MIN_PWM_LINEAR   40
#define MAX_PWM_LINEAR   100
#define MIN_PWM_TURN     80
#define MAX_PWM_TURN     130
#define CMD_TIMEOUT_MS   2000

// ── Arm constants ─────────────────────────────────────────────────────────────
#define STEPS_PER_MM     6.25f
#define SERVO_MIN        76
#define SERVO_MAX        143
#define SERVO_SETTLE_MS  500
#define SERVO_STEP_MS    15               // ms between each 1-degree step

// ── Arm command modes (data[2]) ───────────────────────────────────────────────
#define MODE_SERVO       0
#define MODE_STEPPER     1
#define MODE_RELAY       2

// ── Arm status values published on arm_status ─────────────────────────────────
#define STATUS_IDLE          0
#define STATUS_SERVO_DONE    1
#define STATUS_STEPPER_DONE  2
#define STATUS_RELAY_DONE    3

// ── Error check macros ────────────────────────────────────────────────────────
#define RCCHECK(fn)     { rcl_ret_t rc = fn; if (rc != RCL_RET_OK) { error_loop(); } }
#define RCSOFTCHECK(fn) { rcl_ret_t rc = fn; if (rc != RCL_RET_OK) {} }

// ═════════════════════════════════════════════════════════════════════════════
//  Hardware objects
// ═════════════════════════════════════════════════════════════════════════════
AccelStepper             stepper(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);
Adafruit_PWMServoDriver  pwm = Adafruit_PWMServoDriver();

void setServoAngle(uint8_t channel, int angle) {
    angle = constrain(angle, 0, 180);
    int pulse = map(angle, 0, 180, SERVO_PULSE_MIN, SERVO_PULSE_MAX);
    pwm.setPWM(channel, 0, pulse);
}

// ═════════════════════════════════════════════════════════════════════════════
//  micro-ROS objects
// ═════════════════════════════════════════════════════════════════════════════
rcl_subscription_t            cmd_vel_sub;
rcl_subscription_t            arm_sub;
rcl_publisher_t               arm_status_pub;
rcl_publisher_t               proximity_pub;      // ── NEW

geometry_msgs__msg__Twist         cmd_vel_msg;
std_msgs__msg__Float32MultiArray  arm_msg;
std_msgs__msg__UInt8              arm_status_msg;
std_msgs__msg__Bool               proximity_msg;   // ── NEW

float arm_msg_data[4];                             // capacity = 4

rclc_executor_t  executor;
rclc_support_t   support;
rcl_allocator_t  allocator;
rcl_node_t       node;

// ═════════════════════════════════════════════════════════════════════════════
//  Drive state
// ═════════════════════════════════════════════════════════════════════════════
unsigned long last_cmd_ms    = 0;
bool          motors_stopped = true;

// ═════════════════════════════════════════════════════════════════════════════
//  Arm state
// ═════════════════════════════════════════════════════════════════════════════
volatile bool  arm_new_cmd       = false;
volatile float pending_value     = 0.0f;
volatile int   pending_mode      = -1;

long           target_steps      = 0;    // persistent absolute step position

bool           motor_enabled     = false;
unsigned long  stop_time         = 0;
bool           motion_in_prog    = false;

bool           servo_settling      = false;
unsigned long  servo_cmd_time      = 0;
int            servo_pos           = 76; // current physical servo position
int            servo_target        = 76; // commanded target
unsigned long  servo_last_step_ms  = 0;

// ═════════════════════════════════════════════════════════════════════════════
//  Proximity sensor state  ── NEW
// ═════════════════════════════════════════════════════════════════════════════
bool           last_sensor_state    = false;
unsigned long  last_sensor_poll     = 0;
unsigned long  last_sensor_periodic = 0;  // periodic heartbeat publish

// ═════════════════════════════════════════════════════════════════════════════
//  Drive helpers
// ═════════════════════════════════════════════════════════════════════════════
void set_motor(uint8_t pwm_pin, uint8_t dir_pin, int motor_dir, float velocity) {
    velocity = constrain(velocity * motor_dir, -1.0f, 1.0f);
    uint8_t duty = (uint8_t)(fabs(velocity) * 255.0f);
    digitalWrite(dir_pin, velocity >= 0.0f ? LOW : HIGH);
    uint8_t ch = (pwm_pin == LEFT_PWM_PIN) ? 0 : 1;
    ledcWrite(ch, duty);
}

void stop_motors() {
    ledcWrite(0, 0);
    ledcWrite(1, 0);
    digitalWrite(LEFT_DIR_PIN,  LOW);
    digitalWrite(RIGHT_DIR_PIN, LOW);
    motors_stopped = true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  cmd_vel callback
// ═════════════════════════════════════════════════════════════════════════════
void cmd_vel_callback(const void * msgin) {
    const geometry_msgs__msg__Twist * msg =
        (const geometry_msgs__msg__Twist *)msgin;

    last_cmd_ms    = millis();
    motors_stopped = false;

    float linear  = -(float)msg->linear.x;   // negate: physical wiring gives reversed linear
    float angular =  (float)msg->angular.z;

    const float max_lin = (MAX_PWM_LINEAR / 255.0f) * MAX_WHEEL_VEL;
    const float min_lin = (MIN_PWM_LINEAR / 255.0f) * MAX_WHEEL_VEL;
    const float max_ang = (MAX_PWM_TURN   / 255.0f) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0f);
    const float min_ang = (MIN_PWM_TURN   / 255.0f) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0f);

    if (fabs(linear) > 0.001f)
        linear = constrain(fabs(linear), min_lin, max_lin) * (linear >= 0.0f ? 1.0f : -1.0f);

    if (fabs(angular) > 0.001f) {
        float ang_min = (fabs(linear) < 0.01f) ? min_ang : 0.0f;
        angular = constrain(fabs(angular), ang_min, max_ang) * (angular >= 0.0f ? 1.0f : -1.0f);
    }

    float v_left  = (linear - angular * (TRACK_WIDTH / 2.0f)) / MAX_WHEEL_VEL;
    float v_right = (linear + angular * (TRACK_WIDTH / 2.0f)) / MAX_WHEEL_VEL;

    float max_v = max(fabs(v_left), fabs(v_right));
    if (max_v > 1.0f) { v_left /= max_v; v_right /= max_v; }

    set_motor(LEFT_PWM_PIN,  LEFT_DIR_PIN,  LEFT_MOTOR_DIR,  v_left);
    set_motor(RIGHT_PWM_PIN, RIGHT_DIR_PIN, RIGHT_MOTOR_DIR, v_right);
}

// ═════════════════════════════════════════════════════════════════════════════
//  arm_callback
//  Relay → handled + ACK'd immediately (instantaneous).
//  Servo / stepper → posted to volatile flags; loop() does the work.
// ═════════════════════════════════════════════════════════════════════════════
void arm_callback(const void * msgin) {
    const std_msgs__msg__Float32MultiArray * m =
        (const std_msgs__msg__Float32MultiArray *)msgin;

    if (m->data.size < 3) return;   // malformed — ignore

    int mode = (int)m->data.data[2];

    if (mode == MODE_RELAY) {
        bool relay_on = (m->data.data[1] > 0.5f);
        digitalWrite(RELAY_PIN, relay_on ? HIGH : LOW);
        arm_status_msg.data = STATUS_RELAY_DONE;
        RCSOFTCHECK(rcl_publish(&arm_status_pub, &arm_status_msg, NULL));
        return;
    }

    // Only accept a new stepper command when not mid-motion
    if (mode == MODE_STEPPER && motion_in_prog) return;

    pending_value = m->data.data[0];
    pending_mode  = mode;
    arm_new_cmd   = true;
}

// ═════════════════════════════════════════════════════════════════════════════
//  publish_status
// ═════════════════════════════════════════════════════════════════════════════
void publish_status(uint8_t status) {
    arm_status_msg.data = status;
    RCSOFTCHECK(rcl_publish(&arm_status_pub, &arm_status_msg, NULL));
}

// ═════════════════════════════════════════════════════════════════════════════
//  error_loop — blinks LED, never returns
// ═════════════════════════════════════════════════════════════════════════════
void error_loop() {
    stop_motors();
    while (true) {
        digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
        delay(100);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
//  setup
// ═════════════════════════════════════════════════════════════════════════════
void setup() {
    // ── Drive pins ──────────────────────────────────────────────────────────
    pinMode(LEFT_PWM_PIN,  OUTPUT);
    pinMode(RIGHT_PWM_PIN, OUTPUT);
    pinMode(LEFT_DIR_PIN,  OUTPUT);
    pinMode(RIGHT_DIR_PIN, OUTPUT);
    pinMode(LED_BUILTIN,   OUTPUT);

    // Hold Cytron inputs in a known neutral state before LEDC takes over
    digitalWrite(LEFT_PWM_PIN,  LOW);
    digitalWrite(RIGHT_PWM_PIN, LOW);
    digitalWrite(LEFT_DIR_PIN,  LOW);
    digitalWrite(RIGHT_DIR_PIN, LOW);
    delay(300);

    ledcSetup(0, PWM_FREQ, PWM_RESOLUTION);
    ledcAttachPin(LEFT_PWM_PIN, 0);
    ledcSetup(1, PWM_FREQ, PWM_RESOLUTION);
    ledcAttachPin(RIGHT_PWM_PIN, 1);
    stop_motors();

    // ── Arm pins ────────────────────────────────────────────────────────────
    pinMode(RELAY_PIN, OUTPUT);
    digitalWrite(RELAY_PIN, LOW);   // gripper open on boot

    stepper.setMaxSpeed(1500);
    stepper.setAcceleration(500);
    stepper.setCurrentPosition(0);
    target_steps = 0;

    Wire.begin();
    pwm.begin();
    pwm.setPWMFreq(SERVO_FREQ);
    delay(10);
    setServoAngle(SERVO_TOGGLE_CH, servo_pos);

    // ── Proximity sensor ── NEW ─────────────────────────────────────────────
    pinMode(SENSOR_PIN, INPUT);
    // Read initial state so we don't fire a spurious publish on first loop
    last_sensor_state = (digitalRead(SENSOR_PIN) == LOW);

    // ── micro-ROS transport ─────────────────────────────────────────────────
    set_microros_transports();
    delay(2000);

    allocator = rcl_get_default_allocator();
    RCCHECK(rclc_support_init(&support, 0, NULL, &allocator));
    RCCHECK(rclc_node_init_default(&node, "robot_controller_node", "", &support));

    // ── cmd_vel subscriber ──────────────────────────────────────────────────
    RCCHECK(rclc_subscription_init_default(
        &cmd_vel_sub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist),
        "/cmd_vel"));

    // ── arm_command subscriber ──────────────────────────────────────────────
    arm_msg.data.data     = arm_msg_data;
    arm_msg.data.size     = 0;
    arm_msg.data.capacity = 4;

    RCCHECK(rclc_subscription_init_default(
        &arm_sub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float32MultiArray),
        "arm_command"));

    // ── arm_status publisher ────────────────────────────────────────────────
    RCCHECK(rclc_publisher_init_default(
        &arm_status_pub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, UInt8),
        "arm_status"));

    // ── proximity_sensor publisher ── NEW ───────────────────────────────────
    // true  = object detected (pin LOW)
    // false = clear           (pin HIGH)
    RCCHECK(rclc_publisher_init_default(
        &proximity_pub, &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Bool),
        "proximity_sensor"));

    // ── Executor — 2 subscriptions (publishers need no executor entry) ──────
    RCCHECK(rclc_executor_init(&executor, &support.context, 2, &allocator));
    RCCHECK(rclc_executor_add_subscription(
        &executor, &cmd_vel_sub, &cmd_vel_msg, &cmd_vel_callback, ON_NEW_DATA));
    RCCHECK(rclc_executor_add_subscription(
        &executor, &arm_sub, &arm_msg, &arm_callback, ON_NEW_DATA));

    digitalWrite(LED_BUILTIN, HIGH);   // solid = node running
}

// ═════════════════════════════════════════════════════════════════════════════
//  loop
// ═════════════════════════════════════════════════════════════════════════════
void loop() {
    // ① Non-blocking spin (0 ns timeout) — never delays stepper.run()
    RCSOFTCHECK(rclc_executor_spin_some(&executor, RCL_MS_TO_NS(0)));

    // ② Process new arm command posted by callback
    if (arm_new_cmd) {
        arm_new_cmd = false;

        if (pending_mode == MODE_SERVO) {
            servo_target   = constrain((int)pending_value, SERVO_MIN, SERVO_MAX);
            servo_settling = true;
            // ACK sent after sweep reaches target + SERVO_SETTLE_MS (block ⑤)

        } else if (pending_mode == MODE_STEPPER) {
            // Accumulate relative mm delta into an absolute step position
            target_steps += (long)(pending_value * STEPS_PER_MM);

            stepper.enableOutputs();
            stepper.moveTo(target_steps);
            motor_enabled  = true;
            motion_in_prog = true;
            stop_time      = 0;
            // ACK sent after distanceToGo==0 + 1 s hold-off (block ④)
        }
    }

    // ③ Stepper pulse generation — must run every iteration
    stepper.run();

    // ④ Stepper completion: distanceToGo==0 → 1 s hold-off → STEPPER_DONE
    if (motor_enabled) {
        if (stepper.distanceToGo() == 0) {
            if (stop_time == 0) stop_time = millis();

            if (millis() - stop_time > 1000) {
                stepper.disableOutputs();
                motor_enabled  = false;
                motion_in_prog = false;
                stop_time      = 0;
                publish_status(STATUS_STEPPER_DONE);
            }
        } else {
            stop_time = 0;   // still moving — reset hold-off timer
        }
    }

    // ⑤ Servo slow sweep — 1° per SERVO_STEP_MS toward target
    if (servo_settling) {
        if (servo_pos != servo_target) {
            if (millis() - servo_last_step_ms >= SERVO_STEP_MS) {
                servo_last_step_ms = millis();
                servo_pos += (servo_pos < servo_target) ? 1 : -1;
                setServoAngle(SERVO_TOGGLE_CH, servo_pos);
            }
        } else {
            // Arrived — wait one settle window then ACK
            if (servo_cmd_time == 0) servo_cmd_time = millis();
            if (millis() - servo_cmd_time > SERVO_SETTLE_MS) {
                servo_settling = false;
                servo_cmd_time = 0;
                publish_status(STATUS_SERVO_DONE);
            }
        }
    }

    // ⑥ Drive watchdog — stop motors if /cmd_vel goes silent
    if (!motors_stopped && (millis() - last_cmd_ms > CMD_TIMEOUT_MS)) {
        stop_motors();
    }

    // ⑦ Proximity sensor poll — publish ONLY on state change  ── NEW
    //    ~2 µs overhead per loop (one digitalRead + millis compare).
    //    Uses RCSOFTCHECK so a missed publish never crashes the node.
    if (millis() - last_sensor_poll >= SENSOR_POLL_MS) {
        last_sensor_poll = millis();

        bool detected = (digitalRead(SENSOR_PIN) == LOW);  // LOW = object present

        if (detected != last_sensor_state) {
            last_sensor_state  = detected;
            proximity_msg.data = detected;
            RCSOFTCHECK(rcl_publish(&proximity_pub, &proximity_msg, NULL));
        }
    }
}
